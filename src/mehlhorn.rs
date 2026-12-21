//! Mehlhorn's Steiner tree approximation, for comparison with the scheduler's search
//! (steinertree.rs) under `--compare-mehlhorn`. It takes the same roots and terminals,
//! and follows the same rules for T gates: the patch whose state is consumed is a leaf,
//! and a ready root supplies it only when it is the only root and the product has a
//! single terminal.
//!
//! 1. A breadth-first search from every root at once, run to exhaustion, labels each
//!    free patch with the root that reaches it first (its region), its distance and its
//!    BFS parent.
//! 2. An edge between two regions is a bridge of length dist(u) + 1 + dist(v). The
//!    shortest is kept for each pair of regions.
//! 3. Kruskal over the bridges gives a minimum spanning tree over the roots, and each
//!    chosen bridge is expanded into its edge and the BFS chains behind its ends. Chains
//!    of one region lie in its BFS tree, so the union is a tree.
//! 4. For a T gate, the ready magic patch with the shortest chain that is not already in
//!    the tree is joined to it by that chain, as a leaf.
//!
//! On a unit-weight grid of N patches with k roots this costs O(N + k^2 log k). For a
//! fixed set of roots the tree is within 2 - 2/k of a minimum Steiner tree; the choice
//! of one magic patch from many, which must be a leaf, is outside that guarantee.

use crate::node::NodeType;
use crate::pauliproduct::GateType;
use crate::steinertree::SteinerTree;
use crate::topograph::TopoGraph;
use crate::treegraph::TreeGraph;
use std::collections::VecDeque;

const NONE: u16 = u16::MAX;

pub(crate) struct Mehlhorn {
    region: Vec<u16>,
    dist: Vec<u32>,
    parent: Vec<u16>,
    stamp: Vec<u32>,
    generation: u32,
    queue: VecDeque<u16>,
    /// `bridges[a * k + b]` = (length, u, v), the shortest bridge between regions a < b.
    bridges: Vec<(u32, u16, u16)>,
    /// Ready magic patches reached: (chain length, patch, patch it is joined to).
    ready: Vec<(u32, u16, u16)>,
    sets: Vec<usize>,
    /// Patches the last call took off the queue.
    pub n_visited: usize,
}

impl Mehlhorn {
    pub(crate) fn new(n_nodes: usize) -> Self {
        Mehlhorn {
            region: vec![NONE; n_nodes],
            dist: vec![0; n_nodes],
            parent: vec![NONE; n_nodes],
            stamp: vec![0; n_nodes],
            generation: 0,
            queue: VecDeque::with_capacity(n_nodes),
            bridges: Vec::new(),
            ready: Vec::new(),
            sets: Vec::new(),
            n_visited: 0,
        }
    }

    #[inline]
    fn region_of(&self, v: u16) -> u16 {
        if self.stamp[v as usize] == self.generation { self.region[v as usize] } else { NONE }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.sets[x] != x {
            self.sets[x] = self.sets[self.sets[x]];
            x = self.sets[x];
        }
        x
    }

    /// Adds `x` and its BFS chain back to its root.
    fn add_chain(&self, topo: &TopoGraph, tree: &mut TreeGraph, mut x: u16) {
        if !tree.contains_node(x) {
            tree.add_node(topo.node(x), topo.label(x));
        }
        loop {
            let p = self.parent[x as usize];
            if p == x || tree.contains_edge(x, p) {
                return;
            }
            if !tree.contains_node(p) {
                tree.add_node(topo.node(p), topo.label(p));
            }
            tree.add_edge(x, p);
            x = p;
        }
    }

    pub(crate) fn compute(
        &mut self, topo: &TopoGraph, used: &[bool], root_ids: &[u16], terminal_nodes: &[u16],
        gate_type: GateType,
    ) -> Option<TreeGraph> {
        let is_t = gate_type.is_t();
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.stamp.fill(0);
            self.generation = 1;
        }
        self.queue.clear();
        self.ready.clear();
        self.n_visited = 0;
        let mut roots: Vec<u16> = Vec::with_capacity(root_ids.len());
        for &r in root_ids {
            if !roots.contains(&r) {
                roots.push(r);
            }
        }
        let k = roots.len();
        self.bridges.clear();
        self.bridges.resize(k * k, (u32::MAX, NONE, NONE));
        let is_ready = |id: u16| {
            topo.node(id).node_type == NodeType::Magic
                && topo.cultivation_times[id as usize] == 0
                && !used[id as usize]
        };
        let mut tree = SteinerTree::root_tree(&roots, terminal_nodes, topo);
        for (i, &r) in roots.iter().enumerate() {
            self.region[r as usize] = i as u16;
            self.stamp[r as usize] = self.generation;
            self.dist[r as usize] = 0;
            self.parent[r as usize] = r;
            self.queue.push_back(r);
            if is_t && is_ready(r) && k == 1 && terminal_nodes.len() == 1 {
                self.ready.push((0, r, r));
            }
        }
        while let Some(v) = self.queue.pop_front() {
            self.n_visited += 1;
            let (rv, dv) = (self.region[v as usize], self.dist[v as usize]);
            for &nb in topo.node(v).nbs_slice() {
                let node = topo.node(nb);
                if used[nb as usize] || node.node_type == NodeType::Data {
                    continue;
                }
                let rn = self.region_of(nb);
                if !node.is_routing() {
                    // Bus routing: a magic patch can only end the tree.
                    if is_t && rn == NONE && is_ready(nb) {
                        self.region[nb as usize] = rv;
                        self.stamp[nb as usize] = self.generation;
                        self.ready.push((dv + 1, nb, v));
                    }
                    continue;
                }
                if rn == NONE {
                    self.region[nb as usize] = rv;
                    self.stamp[nb as usize] = self.generation;
                    self.dist[nb as usize] = dv + 1;
                    self.parent[nb as usize] = v;
                    self.queue.push_back(nb);
                    if is_t && is_ready(nb) {
                        self.ready.push((dv + 1, nb, v));
                    }
                } else if rn != rv {
                    let len = dv + 1 + self.dist[nb as usize];
                    let (a, b, u, w) = if rv < rn { (rv, rn, v, nb) } else { (rn, rv, nb, v) };
                    let slot = &mut self.bridges[a as usize * k + b as usize];
                    if len < slot.0 {
                        *slot = (len, u, w);
                    }
                }
            }
        }
        let mut edges: Vec<(u32, u16, u16)> = Vec::new();
        for a in 0..k {
            for b in (a + 1)..k {
                let len = self.bridges[a * k + b].0;
                if len != u32::MAX {
                    edges.push((len, a as u16, b as u16));
                }
            }
        }
        edges.sort_unstable();
        self.sets.clear();
        self.sets.extend(0..k);
        let mut n_joined = 0;
        for (_, a, b) in edges {
            if n_joined + 1 == k {
                break;
            }
            let (sa, sb) = (self.find(a as usize), self.find(b as usize));
            if sa == sb {
                continue;
            }
            self.sets[sa] = sb;
            n_joined += 1;
            let (_, u, w) = self.bridges[a as usize * k + b as usize];
            self.add_chain(topo, &mut tree, u);
            self.add_chain(topo, &mut tree, w);
            if !tree.contains_edge(u, w) {
                tree.add_edge(u, w);
            }
        }
        if n_joined + 1 != k {
            return None;
        }
        let cultivator = if is_t {
            self.ready.sort_unstable();
            let &(len, m, p) =
                self.ready.iter().find(|&&(len, m, _)| len == 0 || !tree.contains_node(m))?;
            if len > 0 {
                self.add_chain(topo, &mut tree, p);
                tree.add_node(topo.node(m), topo.label(m));
                tree.add_edge(p, m);
            }
            Some(m)
        } else {
            None
        };
        tree.root_node_id = cultivator.or(Some(root_ids[0]));
        tree.trim_dangling_nodes();
        SteinerTree::attach_missing_terminals(terminal_nodes, topo, &mut tree, cultivator)?;
        Some(tree)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::Node;

    /// The patches of `tree` stay connected, and for a T gate its magic patch has one
    /// neighbour in the tree.
    fn check(tree: &TreeGraph, is_t: bool) {
        let nodes: Vec<u16> = tree.iter_nodes().collect();
        let mut seen = vec![nodes[0]];
        let mut i = 0;
        while i < seen.len() {
            for &nb in tree.nbs(seen[i]) {
                if !seen.contains(&nb) {
                    seen.push(nb);
                }
            }
            i += 1;
        }
        assert_eq!(seen.len(), nodes.len(), "tree is not connected");
        if is_t {
            assert_eq!(tree.nbs(tree.root_node_id.unwrap()).len(), 1);
        }
    }

    #[test]
    fn trees_match_the_search_in_size_and_obey_the_t_gate_rules() {
        // Every pair of qubits on 16-qubit layouts, as a CX and as a T gate with each of
        // a few magic patches the only ready one: Mehlhorn's tree connects, joins its
        // magic patch on one side, and for two roots is no larger than the search's.
        for magic_routing in [false, true] {
            Node::set_magic_routing(magic_routing);
            let mut topo = TopoGraph::new();
            topo.set_topo(16, &"d".to_string(), &"".to_string(), &0, magic_routing, 1, false);
            let used = vec![false; topo.n_nodes];
            let magic_ids: Vec<u16> = topo
                .iter_nodes()
                .filter(|n| n.node_type == NodeType::Magic)
                .map(|n| n.id)
                .collect();
            let mut mh = Mehlhorn::new(topo.n_nodes);
            let mut st = SteinerTree::new(topo.n_nodes);
            let mut n_checked = 0;
            for &ready in magic_ids.iter().step_by(5) {
                for &id in &magic_ids {
                    topo.cultivation_times[id as usize] = if id == ready { 0 } else { 5 };
                }
                for q0 in 0..16u16 {
                    for q1 in (q0 + 1)..16u16 {
                        let terms =
                            vec![topo.get_data_node_id(q0, 'X'), topo.get_data_node_id(q1, 'X')];
                        let mut roots: Vec<u16> = Vec::new();
                        for &d in &terms {
                            if let Some(r) = topo
                                .node(d)
                                .nbs_slice()
                                .iter()
                                .copied()
                                .find(|&nb| topo.node(nb).is_routing())
                            {
                                if !roots.contains(&r) {
                                    roots.push(r);
                                }
                            }
                        }
                        for gate in [GateType::CX, GateType::T] {
                            let a = mh.compute(&topo, &used, &roots, &terms, gate);
                            let b = st.compute(&topo, &used, &roots, &terms, gate);
                            if let Some(t) = &a {
                                check(t, gate.is_t());
                            }
                            if let (Some(a), Some(b), GateType::CX) = (&a, &b, gate) {
                                assert!(a.iter_nodes().count() <= b.iter_nodes().count());
                            }
                            n_checked += a.is_some() as usize;
                        }
                    }
                }
            }
            assert!(n_checked > 0);
        }
        Node::set_magic_routing(true);
    }
}
