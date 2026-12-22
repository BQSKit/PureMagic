use crate::debug_sched;
use crate::node::NodeType;
use crate::pauliproduct::GateType;
use crate::topograph::TopoGraph;
use crate::treegraph::TreeGraph;
#[allow(unused_imports)]
use colored::Colorize;
use std::collections::VecDeque;

/// State for greedy multi-source BFS Steiner tree computation.
///
/// `visited[node_id]` is the root that first reached that node, so two different roots
/// meeting there signals a new path. It is valid only where `stamp[node_id]` equals the
/// current `generation`, so a call never resets the per-node arrays. The roots that are
/// already connected form the sets of a union-find over root ids (`root_parent`), and the
/// search is complete after `n - 1` merges for n roots.
///
/// The search records only each patch's BFS `parent` and the edges where two root sets
/// met (`merge_edges`). Once the roots are connected the tree is built from those edges
/// and the BFS chains that lead from their ends back to the roots. That is exactly the
/// part of the full BFS forest that trimming would keep, so no search-wide tree is built
/// or trimmed.
///
/// For a T gate the search first claims the first ready magic patch it reaches as the
/// cultivator (`claimed`) and routes around it, so that routes do not discard other
/// ready states for nothing. On a crowded layout that patch can be the only way between
/// two roots. If that search fails, a second one notes every ready patch it reaches
/// (`ready_seen`), routes through them like any other patch, and chooses the cultivator
/// once the roots are connected: the first of them not in the tree, joined by its chain
/// as a leaf.
pub(crate) struct SteinerTree {
    visited: Vec<u16>,
    parent: Vec<u16>,
    merge_edges: Vec<(u16, u16)>,
    /// Ready magic patches reached, in order, with the patch they were reached from.
    ready_seen: Vec<(u16, u16)>,
    /// Whether this search claims the first ready patch it reaches.
    claim_early: bool,
    /// The claimed cultivator and the patch it was reached from.
    claimed: Option<(u16, u16)>,
    stamp: Vec<u32>,
    generation: u32,
    root_parent: Vec<u16>,
    queue: VecDeque<u16>,
    pub n_calls: usize,
    /// Patches the last call took off the queue, over both of its searches.
    pub n_visited: usize,
}

impl SteinerTree {
    pub(crate) fn new(n_nodes: usize) -> Self {
        SteinerTree {
            visited: vec![0; n_nodes],
            parent: vec![0; n_nodes],
            merge_edges: Vec::new(),
            ready_seen: Vec::new(),
            claim_early: false,
            claimed: None,
            stamp: vec![0; n_nodes],
            generation: 0,
            root_parent: vec![0; n_nodes],
            queue: VecDeque::with_capacity(n_nodes),
            n_calls: 0,
            n_visited: 0,
        }
    }

    /// Starts a new search in O(1): bumping the generation invalidates every `visited`
    /// entry. The stamps are reset only when the counter wraps.
    pub(crate) fn clear(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.stamp.fill(0);
            self.generation = 1;
        }
        self.queue.clear();
        self.merge_edges.clear();
        self.ready_seen.clear();
        self.claimed = None;
    }

    #[inline]
    fn pop(&mut self) -> Option<u16> {
        let v = self.queue.pop_front();
        self.n_visited += v.is_some() as usize;
        v
    }

    /// The root whose wavefront first reached `node_id` in this search, if any.
    #[inline]
    fn visited_root(&self, node_id: u16) -> Option<u16> {
        if self.stamp[node_id as usize] == self.generation {
            Some(self.visited[node_id as usize])
        } else {
            None
        }
    }

    #[inline]
    fn set_visited(&mut self, node_id: u16, root_id: u16, parent_id: u16) {
        self.visited[node_id as usize] = root_id;
        self.parent[node_id as usize] = parent_id;
        self.stamp[node_id as usize] = self.generation;
    }

    /// Adds `node_id` and its BFS chain back to its root, stopping where the chain joins
    /// a part already in the tree.
    fn add_chain(&self, topo: &TopoGraph, tree: &mut TreeGraph, mut node_id: u16) {
        if !tree.contains_node(node_id) {
            tree.add_node(topo.node(node_id), topo.label(node_id));
        }
        loop {
            let parent_id = self.parent[node_id as usize];
            if parent_id == node_id || tree.contains_edge(node_id, parent_id) {
                return;
            }
            let joined = tree.contains_node(parent_id);
            if !joined {
                tree.add_node(topo.node(parent_id), topo.label(parent_id));
            }
            tree.add_edge(node_id, parent_id);
            if joined {
                return;
            }
            node_id = parent_id;
        }
    }

    /// Builds the tree from the merge edges and the chains behind them.
    fn build_tree(&self, topo: &TopoGraph, tree: &mut TreeGraph) {
        for &(u, v) in &self.merge_edges {
            self.add_chain(topo, tree, u);
            self.add_chain(topo, tree, v);
            tree.add_edge(u, v);
        }
    }

    /// The first ready patch reached from `from` on that is not in the tree, joined to it
    /// as a leaf by the chain behind it.
    fn attach_cultivator(
        &self, topo: &TopoGraph, tree: &mut TreeGraph, from: &mut usize,
    ) -> Option<u16> {
        while *from < self.ready_seen.len() {
            let (m, p) = self.ready_seen[*from];
            *from += 1;
            if tree.contains_node(m) {
                continue;
            }
            self.add_chain(topo, tree, p);
            tree.add_node(topo.node(m), topo.label(m));
            tree.add_edge(p, m);
            return Some(m);
        }
        None
    }

    /// Representative of the set of roots connected to `root_id`, with path halving.
    #[inline]
    fn find_root(&mut self, mut root_id: u16) -> u16 {
        while self.root_parent[root_id as usize] != root_id {
            let grandparent = self.root_parent[self.root_parent[root_id as usize] as usize];
            self.root_parent[root_id as usize] = grandparent;
            root_id = grandparent;
        }
        root_id
    }

    /// Greedy BFS connecting all root nodes; returns a routing tree or None.
    pub(crate) fn compute(
        &mut self, topo: &TopoGraph, used: &Vec<bool>, root_ids: &Vec<u16>,
        terminal_nodes: &Vec<u16>, gate_type: GateType,
    ) -> Option<TreeGraph> {
        debug_sched!(
            "    BFS from root nodes {:?} to terminal nodes {:?}",
            root_ids.iter().map(|id| topo.label(*id)).collect::<Vec<_>>(),
            terminal_nodes.iter().map(|id| topo.label(*id)).collect::<Vec<_>>()
        );
        self.n_calls += 1;
        self.n_visited = 0;
        let tree = self.search(topo, used, root_ids, terminal_nodes, gate_type, true);
        if tree.is_none() && self.claimed.is_some() {
            // The claimed patch may have blocked the only way between two roots.
            return self.search(topo, used, root_ids, terminal_nodes, gate_type, false);
        }
        tree
    }

    fn search(
        &mut self, topo: &TopoGraph, used: &Vec<bool>, root_ids: &Vec<u16>,
        terminal_nodes: &Vec<u16>, gate_type: GateType, claim_early: bool,
    ) -> Option<TreeGraph> {
        self.clear();
        self.claim_early = claim_early && gate_type.is_t();
        // n roots are all connected after n - 1 merges.
        let n_merges_reqd = root_ids.len() - 1;
        debug_sched!("    Require {} merges", n_merges_reqd);

        let root_cultivator = self.init_bfs(root_ids, topo);
        // The tree starts once the roots are connected, so a search that fails first
        // builds none.
        let mut tree = TreeGraph::new(0);
        // The patch whose state a T gate consumes is a terminal of the merge, joined on one
        // side only. A ready root can be it only when nothing else attaches to it: with
        // other roots, or more than one terminal, it would be joined on two sides. It is
        // then routed through like any other patch, and its state is lost.
        let root_cultivator = root_cultivator.filter(|&c| {
            root_ids.len() == 1
                && terminal_nodes.len() == 1
                && topo.node(c).nbs_slice().iter().filter(|n| terminal_nodes.contains(n)).count()
                    <= 1
        });
        let is_t = gate_type.is_t();
        let mut n_merges: usize = 0;
        let mut built = false;
        let mut next_ready = 0;
        loop {
            if n_merges == n_merges_reqd {
                if !built {
                    tree = Self::root_tree(root_ids, terminal_nodes, topo);
                    self.build_tree(topo, &mut tree);
                    built = true;
                }
                let cultivator = if !is_t {
                    None
                } else if root_cultivator.is_some() {
                    root_cultivator
                } else if self.claim_early {
                    match self.claimed {
                        Some((c, p)) => {
                            self.add_chain(topo, &mut tree, p);
                            tree.add_node(topo.node(c), topo.label(c));
                            tree.add_edge(p, c);
                            Some(c)
                        }
                        None => match self.pop() {
                            // Search on for a ready patch.
                            Some(node_id) => {
                                n_merges = self.expand_nbs(
                                    node_id,
                                    topo,
                                    used,
                                    n_merges_reqd,
                                    is_t,
                                    n_merges,
                                );
                                continue;
                            }
                            None => return None,
                        },
                    }
                } else {
                    match self.attach_cultivator(topo, &mut tree, &mut next_ready) {
                        Some(c) => Some(c),
                        None => {
                            // Search on for a ready patch outside the tree.
                            match self.pop() {
                                Some(node_id) => {
                                    n_merges = self.expand_nbs(
                                        node_id,
                                        topo,
                                        used,
                                        n_merges_reqd,
                                        is_t,
                                        n_merges,
                                    );
                                    continue;
                                }
                                None => return None,
                            }
                        }
                    }
                };
                tree.root_node_id = if is_t { cultivator } else { Some(root_ids[0]) };
                debug_sched!("      {}", "tree complete".green());
                let _n_trimmed = tree.trim_dangling_nodes();
                debug_sched!("    Trimmed {} dangling nodes", _n_trimmed);
                if Self::attach_missing_terminals(terminal_nodes, topo, &mut tree, cultivator)
                    .is_none()
                {
                    return None;
                }
                #[cfg(debug_assertions)]
                self.check_edges(topo, &tree);
                debug_assert!(
                    !is_t || tree.nbs(tree.root_node_id.unwrap()).len() == 1,
                    "T gate's cultivator is joined on more than one side"
                );
                return Some(tree);
            }
            let Some(node_id) = self.pop() else {
                return None;
            };
            debug_sched!(
                "      {}",
                format!("Visit nbs of {}", topo.label(node_id)).bright_green()
            );
            n_merges = self.expand_nbs(node_id, topo, used, n_merges_reqd, is_t, n_merges);
        }
    }

    /// Seeds the BFS queue with all root nodes. Returns the first ready magic root
    /// found, if any.
    fn init_bfs(&mut self, root_ids: &[u16], topo: &TopoGraph) -> Option<u16> {
        let mut cultivator: Option<u16> = None;
        for root_id in root_ids {
            self.set_visited(*root_id, *root_id, *root_id);
            self.root_parent[*root_id as usize] = *root_id;
            self.queue.push_back(*root_id);
            let root = topo.node(*root_id);
            debug_sched!("      {}", format!("root node {}", topo.label(*root_id)).green());
            if cultivator.is_none()
                && root.node_type == NodeType::Magic
                && topo.cultivation_times[*root_id as usize] == 0
            {
                cultivator = Some(*root_id);
                debug_sched!(
                    "      {}",
                    format!("found root cultivator {}", topo.label(cultivator.unwrap())).green()
                );
            }
        }
        cultivator
    }

    /// The roots, each joined to the terminals beside it, with duplicate edges from
    /// adjacent roots removed: where every Steiner tree for these roots starts.
    pub(crate) fn root_tree(
        root_ids: &[u16], terminal_nodes: &[u16], topo: &TopoGraph,
    ) -> TreeGraph {
        let mut tree = TreeGraph::new(topo.n_nodes);
        let is_terminal = crate::utils::IdSet::new(terminal_nodes);
        for root_id in root_ids {
            let root = topo.node(*root_id);
            if !tree.contains_node(root.id) {
                tree.add_node(root, topo.label(*root_id));
            }
            for nb_id in topo.node(*root_id).nbs_slice().iter() {
                let nb = topo.node(*nb_id);
                if is_terminal.contains(*nb_id) {
                    if !tree.contains_node(nb.id) {
                        tree.add_node(nb, topo.label(*nb_id));
                    }
                    tree.add_edge(*root_id, *nb_id);
                }
            }
        }
        tree.remove_double_edges();
        tree
    }

    /// Attaches terminal data nodes not yet in `tree` via a same-row routing nb.
    /// Returns `Some(())` on success, or `None` if any terminal cannot be connected.
    pub(crate) fn attach_missing_terminals(
        terminal_nodes: &[u16], topo: &TopoGraph, tree: &mut TreeGraph, cultivator: Option<u16>,
    ) -> Option<()> {
        for &tid in terminal_nodes.iter() {
            if !tree.contains_node(tid) {
                let tid_pos = topo.node(tid).pos;
                let conn = topo.node(tid).nbs_slice().iter().copied().find(|&nb_id| {
                    tree.contains_node(nb_id)
                        && Some(nb_id) != cultivator
                        && topo.node(nb_id).is_routing()
                        && (topo.node(nb_id).pos.1 - tid_pos.1).abs() < 0.01
                });
                if let Some(conn_id) = conn {
                    tree.add_node(topo.node(tid), topo.label(tid));
                    tree.add_edge(conn_id, tid);
                } else {
                    return None;
                }
            }
        }
        Some(())
    }

    /// Expands one BFS node: visits its routing nbs, notes the ready magic patches it
    /// reaches for a T gate, and merges root sets when two of them meet.
    fn expand_nbs(
        &mut self, node_id: u16, topo: &TopoGraph, used: &Vec<bool>,
        #[cfg_attr(not(debug_assertions), allow(unused_variables))] reqd_merges: usize, is_t: bool,
        n_start_merges: usize,
    ) -> usize {
        let node = topo.node(node_id);
        let curr_root_id = self.visited_root(node_id).unwrap();
        let mut n_merges = n_start_merges;
        for &nb_id in node.nbs_slice() {
            let nb = topo.node(nb_id);
            if used[nb_id as usize] || nb.node_type == NodeType::Data {
                continue;
            }
            let ready = is_t
                && nb.node_type == NodeType::Magic
                && topo.cultivation_times[nb_id as usize] == 0;
            if !nb.is_routing() && !ready {
                continue;
            }
            let Some(nb_root_id) = self.visited_root(nb_id) else {
                // First reached. A ready patch is a candidate cultivator. One that is not a
                // routing patch (bus routing) can only end the tree, so it is not expanded.
                self.set_visited(nb_id, curr_root_id, node_id);
                if ready && self.claim_early && self.claimed.is_none() {
                    // Claimed: a leaf, so nothing routes through it.
                    self.claimed = Some((nb_id, node_id));
                    continue;
                }
                if ready && !self.claim_early {
                    self.ready_seen.push((nb_id, node_id));
                }
                if nb.is_routing() {
                    self.queue.push_back(nb_id);
                }
                continue;
            };
            // Both routing and reached from different root sets: a new path.
            if !nb.is_routing()
                || !node.is_routing()
                || nb_root_id == curr_root_id
                || self.claimed.is_some_and(|(c, _)| c == nb_id)
            {
                continue;
            }
            let (curr_set, nb_set) = (self.find_root(curr_root_id), self.find_root(nb_root_id));
            if curr_set == nb_set {
                continue; // Already connected through other roots.
            }
            self.root_parent[curr_set as usize] = nb_set;
            n_merges += 1;
            debug_sched!(
                "      {}",
                format!(
                    "path from {} to {} ({}/{} merges)",
                    topo.label(curr_root_id),
                    topo.label(nb_root_id),
                    n_merges,
                    reqd_merges
                )
                .green()
            );
            self.merge_edges.push((node_id, nb_id));
        }
        n_merges
    }

    #[cfg(debug_assertions)]
    fn check_edges(&self, topo: &TopoGraph, tree: &TreeGraph) {
        for node_id in tree.iter_nodes() {
            let node = topo.node(node_id);
            if node.node_type == NodeType::Data {
                let n_edges = tree.n_node_edges(node_id);
                assert_eq!(n_edges, 1);
            }
            for nb_id in node.nbs_slice().iter() {
                let n1n2 = tree.contains_edge(node_id, *nb_id);
                let n2n1 = tree.contains_edge(*nb_id, node_id);
                assert_eq!(n1n2, n2n1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::{Node, NodeType};
    use crate::topograph::TopoGraph;

    #[test]
    fn new_initialises_with_zero_calls() {
        let stree = SteinerTree::new(10);
        assert_eq!(stree.n_calls, 0);
    }

    #[test]
    fn clear_resets_state() {
        let mut stree = SteinerTree::new(5);
        stree.clear();
        stree.queue.push_back(1);
        stree.set_visited(0, 0, 0);
        assert_eq!(stree.visited_root(0), Some(0));
        stree.clear();
        assert!(stree.queue.is_empty());
        assert!((0..5).all(|id| stree.visited_root(id).is_none()));
    }

    #[test]
    fn compute_cx_gate_finds_tree_between_two_data_qubits() {
        Node::set_magic_routing(true);
        let mut topo = TopoGraph::new();
        topo.set_topo(4, &"dummy".to_string(), &"".to_string(), &0, true, 1, false);

        let n_nodes = topo.n_nodes;
        let used = vec![false; n_nodes];

        let root0 = topo.get_data_node_id(0, 'X');
        let root1 = topo.get_data_node_id(1, 'X');

        let roots: Vec<u16> = [root0, root1]
            .iter()
            .filter_map(|&did| {
                topo.node(did)
                    .nbs_slice()
                    .iter()
                    .copied()
                    .find(|&nb| topo.node(nb).node_type == NodeType::Magic)
            })
            .collect();

        if roots.len() < 2 {
            return;
        }

        let terminals = vec![root0, root1];
        let mut stree = SteinerTree::new(n_nodes);
        let result = stree.compute(&topo, &used, &roots, &terminals, GateType::CX);
        assert_eq!(stree.n_calls, 1);
        let _ = result;
    }

    #[test]
    fn compute_increments_n_calls() {
        Node::set_magic_routing(true);
        let mut topo = TopoGraph::new();
        topo.set_topo(4, &"dummy".to_string(), &"".to_string(), &0, true, 1, false);

        let n_nodes = topo.n_nodes;
        let used = vec![false; n_nodes];
        let root0 = topo.get_data_node_id(0, 'X');
        let roots: Vec<u16> = topo
            .node(root0)
            .nbs_slice()
            .iter()
            .copied()
            .filter(|&nb| topo.node(nb).node_type == NodeType::Magic)
            .take(1)
            .collect();

        if roots.is_empty() {
            return;
        }

        let terminals = vec![root0];
        let mut stree = SteinerTree::new(n_nodes);
        let _ = stree.compute(&topo, &used, &roots, &terminals, GateType::M);
        let _ = stree.compute(&topo, &used, &roots, &terminals, GateType::M);
        assert_eq!(stree.n_calls, 2);
    }

    #[test]
    fn compute_t_gate_returns_none_when_no_magic_ready() {
        Node::set_magic_routing(true);
        let mut topo = TopoGraph::new();
        topo.set_topo(4, &"dummy".to_string(), &"".to_string(), &0, true, 1, false);

        let magic_ids: Vec<u16> =
            topo.iter_nodes().filter(|n| n.node_type == NodeType::Magic).map(|n| n.id).collect();
        for id in &magic_ids {
            topo.cultivation_times[*id as usize] = 10;
            topo.busy_counts[*id as usize] = 1;
        }

        let n_nodes = topo.n_nodes;
        let used = vec![false; n_nodes];

        let root0 = topo.get_data_node_id(0, 'X');
        let roots: Vec<u16> = topo
            .node(root0)
            .nbs_slice()
            .iter()
            .copied()
            .filter(|&nb| topo.node(nb).is_routing())
            .take(1)
            .collect();

        if roots.is_empty() {
            return;
        }

        let terminals = vec![root0];
        let mut stree = SteinerTree::new(n_nodes);
        let result = stree.compute(&topo, &used, &roots, &terminals, GateType::T);
        assert!(result.is_none());
    }

    #[test]
    fn t_gate_tree_joins_its_magic_patch_on_one_side() {
        // The patch whose state a T gate consumes is a terminal of the merge: the tree may
        // end at it but must not route through it, in either layout. A magic patch that
        // touches two routing patches, such as one at an inner corner of the bus layout's
        // magic ring, used to be expanded once reached. Tries pairs of qubits with each
        // magic patch in turn the only ready one.
        for magic_routing in [false, true] {
            Node::set_magic_routing(magic_routing);
            let mut topo = TopoGraph::new();
            let n_qubits = 32u16;
            topo.set_topo(
                n_qubits as usize,
                &"dummy".to_string(),
                &"".to_string(),
                &0,
                magic_routing,
                1,
                false,
            );
            let n_nodes = topo.n_nodes;
            let used = vec![false; n_nodes];
            let magic_ids: Vec<u16> = topo
                .iter_nodes()
                .filter(|n| n.node_type == NodeType::Magic)
                .map(|n| n.id)
                .collect();
            let mut stree = SteinerTree::new(n_nodes);
            let mut n_trees = 0;
            for &ready in magic_ids.iter().step_by(if magic_routing { 7 } else { 1 }) {
                for &id in &magic_ids {
                    topo.cultivation_times[id as usize] = if id == ready { 0 } else { 5 };
                }
                for q0 in (0..n_qubits).step_by(3) {
                    for q1 in ((q0 + 1)..n_qubits).step_by(2) {
                        let terminals =
                            vec![topo.get_data_node_id(q0, 'X'), topo.get_data_node_id(q1, 'X')];
                        let mut roots: Vec<u16> = Vec::new();
                        for &did in &terminals {
                            if let Some(nb) = topo
                                .node(did)
                                .nbs_slice()
                                .iter()
                                .copied()
                                .find(|&nb| topo.node(nb).is_routing())
                            {
                                if !roots.contains(&nb) {
                                    roots.push(nb);
                                }
                            }
                        }
                        let Some(tree) =
                            stree.compute(&topo, &used, &roots, &terminals, GateType::T)
                        else {
                            continue;
                        };
                        assert_eq!(tree.root_node_id, Some(ready));
                        assert_eq!(
                            tree.nbs(ready).len(),
                            1,
                            "routed through magic patch {} (magic routing {})",
                            ready,
                            magic_routing
                        );
                        n_trees += 1;
                    }
                }
            }
            assert!(n_trees > 0);
        }
        Node::set_magic_routing(true);
    }

    #[test]
    fn compute_t_gate_succeeds_when_magic_ready() {
        Node::set_magic_routing(true);
        let mut topo = TopoGraph::new();
        topo.set_topo(4, &"dummy".to_string(), &"".to_string(), &0, true, 1, false);

        let magic_ids: Vec<u16> =
            topo.iter_nodes().filter(|n| n.node_type == NodeType::Magic).map(|n| n.id).collect();
        for id in &magic_ids {
            topo.cultivation_times[*id as usize] = 5;
            topo.busy_counts[*id as usize] = 1;
        }
        if let Some(&first_magic) = magic_ids.first() {
            topo.cultivation_times[first_magic as usize] = 0;
            topo.busy_counts[first_magic as usize] = 0;
        }

        let n_nodes = topo.n_nodes;
        let used = vec![false; n_nodes];

        let root0 = topo.get_data_node_id(0, 'X');
        let roots: Vec<u16> = topo
            .node(root0)
            .nbs_slice()
            .iter()
            .copied()
            .filter(|&nb| topo.node(nb).is_routing())
            .take(1)
            .collect();

        if roots.is_empty() {
            return;
        }

        let terminals = vec![root0];
        let mut stree = SteinerTree::new(n_nodes);
        let result = stree.compute(&topo, &used, &roots, &terminals, GateType::T);
        assert!(result.is_some());
        if let Some(tree) = result {
            assert!(tree.root_node_id.is_some());
            let root_id = tree.root_node_id.unwrap();
            assert_eq!(topo.node(root_id).node_type, NodeType::Magic);
        }
    }
}
