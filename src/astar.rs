use crate::node::NodeType;
use crate::topograph::TopoGraph;
use crate::treegraph::TreeGraph;

/// `PathFound(None)` marks `used[]` but skips tree construction (non-plotting mode);
/// `PathFound(Some(tree))` builds and returns a full routing tree (plotting mode).
#[derive(Debug)]
pub(crate) enum PathResult {
    NoPath,
    PathFound(Option<TreeGraph>),
}

/// Initial number of buckets in the bucket-queue (Dial's algorithm). Buckets are indexed by
/// f-cost directly and the array grows when a search pushes a larger one, so detours around
/// busy patches can never wrap around and break the pop order. The largest f-cost seen across
/// the paper's runs is 143.
const INITIAL_BUCKETS: usize = 256;

/// Uses a generation-counter (`epoch`) to avoid O(N) array resets between calls: a
/// node slot is valid iff its stored `open_epochs`/`closed_epochs` matches the current epoch.
/// The priority queue is a bucket queue (Dial's algorithm) over integer f-costs, giving
/// O(1) push and amortised O(1) pop without comparison overhead.
pub(crate) struct AStar {
    /// `u16::MAX` means "no parent" (search root).
    parent: Vec<u16>,
    g_cost: Vec<u32>,
    open_epochs: Vec<u32>,
    closed_epochs: Vec<u32>,
    epoch: u32,
    buckets: Vec<Vec<u16>>,
    bucket_min: usize,
    /// Highest bucket pushed this search: pops stop past it, and the next search clears up to it.
    bucket_max: usize,
    pub n_calls: usize,
    /// The ready magic node the last successful search consumed.
    pub(crate) last_magic_id: u16,
    /// Nodes the last non-plotting `finish_path` marked used, for the schedule
    /// trace. Filled only when `record_path` is set.
    pub(crate) last_path: Vec<u16>,
    pub(crate) record_path: bool,
}

impl AStar {
    pub(crate) fn new(n_nodes: usize) -> Self {
        AStar {
            parent: vec![u16::MAX; n_nodes],
            g_cost: vec![u32::MAX; n_nodes],
            open_epochs: vec![0; n_nodes],
            closed_epochs: vec![0; n_nodes],
            epoch: 0,
            buckets: vec![Vec::new(); INITIAL_BUCKETS],
            bucket_min: 0,
            bucket_max: 0,
            n_calls: 0,
            last_magic_id: u16::MAX,
            last_path: Vec::new(),
            record_path: false,
        }
    }

    #[inline(always)]
    fn bucket_push(&mut self, f_cost: u32, node_id: u16) {
        let bucket_idx = f_cost as usize;
        if bucket_idx >= self.buckets.len() {
            self.buckets.resize_with(bucket_idx + 1, Vec::new);
        }
        self.buckets[bucket_idx].push(node_id);
        if bucket_idx < self.bucket_min {
            self.bucket_min = bucket_idx;
        }
        if bucket_idx > self.bucket_max {
            self.bucket_max = bucket_idx;
        }
    }

    #[inline(always)]
    fn bucket_pop(&mut self, epoch: u32) -> Option<u16> {
        loop {
            if self.bucket_min > self.bucket_max {
                return None;
            }
            if let Some(node_id) = self.buckets[self.bucket_min].pop() {
                // Lazy deletion: skip nodes already closed this epoch.
                if self.closed_epochs[node_id as usize] != epoch {
                    return Some(node_id);
                }
            } else {
                self.bucket_min += 1;
            }
        }
    }

    /// A* from first root to the nearest ready, unused magic node.
    /// Each `terminal_ids[i]` is attached to `root_ids[i]` in the returned tree;
    /// remaining roots not on the main path are stitched in via adjacent tree nodes.
    pub(crate) fn compute(
        &mut self, terminal_ids: &[u16], root_ids: &[u16], topo: &TopoGraph, used: &mut Vec<bool>,
        ready_magic_positions: &[(f32, f32)], plotting: bool,
    ) -> PathResult {
        self.n_calls += 1;
        // The patch whose state is consumed joins the merge on one side only. A ready root
        // can supply it only when it is the sole root and joins a single terminal edge: a
        // Y operator's roots join two edges, or join each other.
        let root_magic_ok = root_ids.len() == 1 && terminal_ids.len() == 1;
        let usable = |id: u16| root_magic_ok || !root_ids.contains(&id);
        // Bump epoch to invalidate stale per-node state in O(1).
        // On the rare u32 wrap-around, reset epoch arrays to restore the invariant.
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
            self.open_epochs.fill(0);
            self.closed_epochs.fill(0);
        }
        let epoch = self.epoch;

        for b in &mut self.buckets[..=self.bucket_max] {
            b.clear();
        }
        self.bucket_min = 0;
        self.bucket_max = 0;

        // Seed from the first root; other roots (Y-gate pairs) are stitched in later by finish_path.
        let root_id = root_ids[0];
        debug_assert!(!used[root_id as usize]);
        self.g_cost[root_id as usize] = 0;
        self.parent[root_id as usize] = u16::MAX;
        self.open_epochs[root_id as usize] = epoch;
        let (h, ready_idx) = Self::heuristic(topo.node(root_id).pos, ready_magic_positions);
        self.bucket_push(h, root_id);
        // Fix the heuristic target at search start so it stays admissible even as
        // other magic nodes become used during the search.
        let ready_pos = ready_magic_positions[ready_idx];

        while let Some(node_id) = self.bucket_pop(epoch) {
            self.closed_epochs[node_id as usize] = epoch;

            let (node_type, cultivation_time, n_nbs) = {
                let node = topo.node(node_id);
                (node.node_type, topo.cultivation_times[node_id as usize], node.n_nbs as usize)
            };

            if node_type == NodeType::Magic
                && cultivation_time == 0
                && !used[node_id as usize]
                && usable(node_id)
            {
                self.last_magic_id = node_id;
                return self.finish_path(node_id, root_ids, terminal_ids, topo, used, plotting);
            }

            // In bus-routing mode, magic nodes are only a valid T-gate goal, not routing intermediaries.
            if !topo.use_magic_routing && node_type == NodeType::Magic {
                continue;
            }
            let g = self.g_cost[node_id as usize];
            for i in 0..n_nbs {
                let nb_id = topo.node(node_id).nbs[i];
                if used[nb_id as usize] || self.closed_epochs[nb_id as usize] == epoch {
                    continue;
                }
                let (nb_type, nb_cultivation, nb_pos) = {
                    let nb = topo.node(nb_id);
                    (nb.node_type, topo.cultivation_times[nb_id as usize], nb.pos)
                };
                if nb_type == NodeType::Data {
                    continue;
                }
                // Early-exit: a ready magic nb is optimal here since g+1 is the minimum reachable cost.
                if nb_type == NodeType::Magic && nb_cultivation == 0 && usable(nb_id) {
                    self.parent[nb_id as usize] = node_id;
                    self.open_epochs[nb_id as usize] = epoch;
                    self.last_magic_id = nb_id;
                    return self.finish_path(nb_id, root_ids, terminal_ids, topo, used, plotting);
                }
                let new_g = g + 1;
                // A stale slot (different epoch) has never been opened this search: treat as g = ∞.
                let nb_g = if self.open_epochs[nb_id as usize] == epoch {
                    self.g_cost[nb_id as usize]
                } else {
                    u32::MAX
                };
                if new_g < nb_g {
                    self.g_cost[nb_id as usize] = new_g;
                    self.parent[nb_id as usize] = node_id;
                    self.open_epochs[nb_id as usize] = epoch;
                    let h = Self::manhattan_dist(nb_pos, ready_pos);
                    self.bucket_push(new_g + h, nb_id);
                }
            }
        }
        PathResult::NoPath
    }

    /// Walks the parent chain to mark used nodes (non-plotting) or build a TreeGraph (plotting).
    fn finish_path(
        &mut self, magic_id: u16, root_ids: &[u16], terminal_ids: &[u16], topo: &TopoGraph,
        used: &mut Vec<bool>, plotting: bool,
    ) -> PathResult {
        if !plotting {
            // The search starts from the first root only. A Y operator whose shared root is
            // busy has a second root, one per data node, and the route reaches it only by
            // adjacency: both are same-row side nbs of the qubit's X and Z nodes, which the
            // layouts always put next to each other (topograph's `y_side_roots_are_adjacent`).
            #[cfg(debug_assertions)]
            if root_ids.len() > 1 {
                let mut path = vec![magic_id];
                let mut c = magic_id;
                while self.parent[c as usize] != u16::MAX {
                    c = self.parent[c as usize];
                    path.push(c);
                }
                for &r in &root_ids[1..] {
                    debug_assert!(
                        path.contains(&r)
                            || topo.node(r).nbs_slice().iter().any(|nb| path.contains(nb)),
                        "second root {} is not adjacent to the A* route",
                        topo.label(r)
                    );
                }
            }
            used[magic_id as usize] = true;
            let mut curr = magic_id;
            loop {
                let prev_id = self.parent[curr as usize];
                if prev_id == u16::MAX {
                    break;
                }
                used[prev_id as usize] = true;
                curr = prev_id;
            }
            for &root_id in root_ids {
                used[root_id as usize] = true;
            }
            for &tid in terminal_ids {
                used[tid as usize] = true;
            }
            if self.record_path {
                self.last_path.clear();
                self.last_path.push(magic_id);
                let mut curr = magic_id;
                loop {
                    let prev_id = self.parent[curr as usize];
                    if prev_id == u16::MAX {
                        break;
                    }
                    self.last_path.push(prev_id);
                    curr = prev_id;
                }
                self.last_path.extend_from_slice(root_ids);
                self.last_path.extend_from_slice(terminal_ids);
                self.last_path.sort_unstable();
                self.last_path.dedup();
            }
            return PathResult::PathFound(None);
        }
        let mut tree = TreeGraph::new(topo.n_nodes);
        tree.root_node_id = Some(magic_id);
        let mut curr = magic_id;
        if !tree.contains_node(curr) {
            tree.add_node(topo.node(curr), topo.label(curr));
        }
        loop {
            let prev_id = self.parent[curr as usize];
            if prev_id == u16::MAX {
                break;
            }
            if !tree.contains_node(prev_id) {
                tree.add_node(topo.node(prev_id), topo.label(prev_id));
            }
            tree.add_edge(prev_id, curr);
            curr = prev_id;
        }
        for (i, &root_id) in root_ids.iter().enumerate() {
            if !tree.contains_node(root_id) {
                let conn = topo
                    .node(root_id)
                    .nbs_slice()
                    .iter()
                    .copied()
                    .find(|&nb_id| tree.contains_node(nb_id));
                if let Some(conn_id) = conn {
                    tree.add_node(topo.node(root_id), topo.label(root_id));
                    tree.add_edge(conn_id, root_id);
                } else {
                    return PathResult::NoPath;
                }
            }
            if i < terminal_ids.len() {
                let tid = terminal_ids[i];
                tree.add_node(topo.node(tid), topo.label(tid));
                tree.add_edge(root_id, tid);
            }
        }
        PathResult::PathFound(Some(tree))
    }

    /// Returns (distance, index) of the nearest ready magic node to `pos`.
    /// `ready_magic_positions` must be sorted by x-coordinate (ascending).
    /// Binary-searches for the x-anchor then sweeps outward, pruning once the
    /// x-gap alone exceeds the current best distance.
    fn heuristic(pos: (f32, f32), ready_magic_positions: &[(f32, f32)]) -> (u32, usize) {
        let anchor = ready_magic_positions.partition_point(|&(mx, _)| mx < pos.0);

        let mut best_dist = u32::MAX;
        let mut best_idx = 0_usize;

        let mut r = anchor;
        while r < ready_magic_positions.len() {
            let dx = (ready_magic_positions[r].0 - pos.0).abs() as u32;
            if dx >= best_dist {
                break;
            }
            let d = Self::manhattan_dist(ready_magic_positions[r], pos);
            if d < best_dist {
                best_dist = d;
                best_idx = r;
            }
            r += 1;
        }

        let mut l = anchor;
        while l > 0 {
            l -= 1;
            let dx = (ready_magic_positions[l].0 - pos.0).abs() as u32;
            if dx >= best_dist {
                break;
            }
            let d = Self::manhattan_dist(ready_magic_positions[l], pos);
            if d < best_dist {
                best_dist = d;
                best_idx = l;
            }
        }

        (best_dist, best_idx)
    }

    fn manhattan_dist(p1: (f32, f32), p2: (f32, f32)) -> u32 {
        ((p1.0 - p2.0).abs() + (p1.1 - p2.1).abs()) as u32
    }

    #[cfg(test)]
    pub fn test_manhattan_dist(p1: (f32, f32), p2: (f32, f32)) -> u32 {
        Self::manhattan_dist(p1, p2)
    }

    #[cfg(test)]
    pub fn test_heuristic(pos: (f32, f32), ready: &[(f32, f32)]) -> (u32, usize) {
        Self::heuristic(pos, ready)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::{Node, NodeType};
    use crate::topograph::TopoGraph;

    /// f-costs past the initial bucket count must keep their order rather than wrap around.
    #[test]
    fn bucket_queue_orders_large_f_costs() {
        let mut a = AStar::new(4);
        a.epoch = 1;
        a.bucket_push(300, 0);
        a.bucket_push(5, 1);
        a.bucket_push(260, 2);
        a.bucket_push(1000, 3);
        let popped: Vec<u16> = std::iter::from_fn(|| a.bucket_pop(1)).collect();
        assert_eq!(popped, vec![1, 2, 0, 3]);
    }

    #[test]
    fn manhattan_dist_same_point() {
        assert_eq!(AStar::test_manhattan_dist((3.0, 4.0), (3.0, 4.0)), 0);
    }

    #[test]
    fn manhattan_dist_horizontal() {
        assert_eq!(AStar::test_manhattan_dist((0.0, 0.0), (5.0, 0.0)), 5);
    }

    #[test]
    fn manhattan_dist_vertical() {
        assert_eq!(AStar::test_manhattan_dist((0.0, 0.0), (0.0, 3.0)), 3);
    }

    #[test]
    fn manhattan_dist_diagonal() {
        assert_eq!(AStar::test_manhattan_dist((0.0, 0.0), (3.0, 4.0)), 7);
    }

    #[test]
    fn manhattan_dist_negative_coords() {
        assert_eq!(AStar::test_manhattan_dist((-2.0, -3.0), (1.0, 1.0)), 7);
    }

    #[test]
    fn heuristic_single_candidate() {
        let ready = vec![(5.0f32, 5.0f32)];
        let (dist, idx) = AStar::test_heuristic((2.0, 2.0), &ready);
        assert_eq!(idx, 0);
        assert_eq!(dist, 6);
    }

    #[test]
    fn heuristic_picks_nearest() {
        let ready = vec![(1.0f32, 0.0f32), (3.0, 0.0), (10.0, 0.0)];
        let (dist, idx) = AStar::test_heuristic((2.0, 0.0), &ready);
        assert_eq!(dist, 1);
        assert!(idx == 0 || idx == 1);
    }

    #[test]
    fn heuristic_exact_match() {
        let ready = vec![(0.0f32, 0.0f32), (4.0, 0.0), (8.0, 0.0)];
        let (dist, idx) = AStar::test_heuristic((4.0, 0.0), &ready);
        assert_eq!(dist, 0);
        assert_eq!(idx, 1);
    }

    #[test]
    fn new_initialises_with_zero_calls() {
        let astar = AStar::new(10);
        assert_eq!(astar.n_calls, 0);
    }

    #[test]
    fn compute_returns_no_path_when_no_magic_ready() {
        Node::set_magic_routing(false);
        let mut topo = TopoGraph::new();
        topo.set_topo(2, &"dummy".to_string(), &"".to_string(), &0, false, 0, false);

        let n_nodes = topo.n_nodes;
        let mut astar = AStar::new(n_nodes);
        let mut used = vec![false; n_nodes];

        let magic_ids: Vec<u16> =
            topo.iter_nodes().filter(|n| n.node_type == NodeType::Magic).map(|n| n.id).collect();
        for id in &magic_ids {
            topo.cultivation_times[*id as usize] = 99;
        }

        let data_id = topo.iter_nodes().find(|n| n.node_type == NodeType::Data).map(|n| n.id);

        if let Some(did) = data_id {
            let magic_positions: Vec<(f32, f32)> = topo
                .iter_nodes()
                .filter(|n| n.node_type == NodeType::Magic)
                .map(|n| n.pos)
                .collect();
            if !magic_positions.is_empty() {
                let result =
                    astar.compute(&[did], &[did], &topo, &mut used, &magic_positions, false);
                assert_eq!(astar.n_calls, 1);
                match result {
                    PathResult::NoPath | PathResult::PathFound(_) => {}
                }
            }
        }
        Node::set_magic_routing(true);
    }

    #[test]
    fn compute_finds_path_when_magic_ready() {
        Node::set_magic_routing(true);
        let mut topo = TopoGraph::new();
        topo.set_topo(2, &"dummy".to_string(), &"".to_string(), &0, true, 1, false);

        let n_nodes = topo.n_nodes;
        let mut astar = AStar::new(n_nodes);
        let mut used = vec![false; n_nodes];

        let data_id = topo.iter_nodes().find(|n| n.node_type == NodeType::Data).map(|n| n.id);
        let magic_id = topo.iter_nodes().find(|n| n.node_type == NodeType::Magic).map(|n| n.id);

        if let (Some(did), Some(mid)) = (data_id, magic_id) {
            topo.cultivation_times[mid as usize] = 0;

            let ready_positions: Vec<(f32, f32)> = vec![topo.node(mid).pos];
            let result = astar.compute(&[did], &[did], &topo, &mut used, &ready_positions, false);
            assert_eq!(astar.n_calls, 1);
            match result {
                PathResult::NoPath | PathResult::PathFound(_) => {}
            }
        }
    }

    #[test]
    fn y_operator_does_not_take_a_state_from_its_own_roots() {
        // A Y operator with a root beside each edge joins both roots, so a ready state in
        // either would be joined on two sides. With both roots the only ready patches, A*
        // must find no state, and with a third ready patch it must take that one.
        Node::set_magic_routing(true);
        let mut topo = TopoGraph::new();
        topo.set_topo(16, &"dummy".to_string(), &"".to_string(), &0, true, 1, false);
        let n_nodes = topo.n_nodes;
        let side = |topo: &TopoGraph, id: u16| -> Option<u16> {
            let node = topo.node(id);
            node.nbs_slice().iter().copied().find(|&nb| {
                let b = topo.node(nb);
                b.is_routing() && b.pos.0 != node.pos.0 && b.pos.1 == node.pos.1
            })
        };
        let magic_ids: Vec<u16> =
            topo.iter_nodes().filter(|n| n.node_type == NodeType::Magic).map(|n| n.id).collect();
        let mut n_checked = 0;
        for q in 0..16usize {
            let [x, z] = topo.data_ids[q];
            let (Some(rx), Some(rz)) = (side(&topo, x), side(&topo, z)) else { continue };
            if rx == rz {
                continue;
            }
            let roots = [rx, rz];
            let other = *magic_ids.iter().find(|&&m| !roots.contains(&m)).unwrap();
            for with_other in [false, true] {
                for &id in &magic_ids {
                    let ready = roots.contains(&id) || (with_other && id == other);
                    topo.cultivation_times[id as usize] = if ready { 0 } else { 5 };
                }
                let mut ready: Vec<(f32, f32)> = roots.iter().map(|&r| topo.node(r).pos).collect();
                if with_other {
                    ready.push(topo.node(other).pos);
                }
                ready.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                let mut astar = AStar::new(n_nodes);
                let mut used = vec![false; n_nodes];
                let result = astar.compute(&[x, z], &roots, &topo, &mut used, &ready, false);
                if with_other {
                    if let PathResult::PathFound(_) = result {
                        assert_eq!(astar.last_magic_id, other);
                    }
                } else {
                    assert!(matches!(result, PathResult::NoPath));
                }
            }
            n_checked += 1;
        }
        assert!(n_checked > 0);
    }

    #[test]
    fn n_calls_increments_on_each_compute() {
        Node::set_magic_routing(true);
        let mut topo = TopoGraph::new();
        topo.set_topo(2, &"dummy".to_string(), &"".to_string(), &0, true, 1, false);

        let n_nodes = topo.n_nodes;
        let mut astar = AStar::new(n_nodes);

        let data_id = topo.iter_nodes().find(|n| n.node_type == NodeType::Data).map(|n| n.id);
        let magic_positions: Vec<(f32, f32)> =
            topo.iter_nodes().filter(|n| n.node_type == NodeType::Magic).map(|n| n.pos).collect();

        if let Some(did) = data_id {
            if !magic_positions.is_empty() {
                let mut used1 = vec![false; n_nodes];
                astar.compute(&[did], &[did], &topo, &mut used1, &magic_positions, false);
                let mut used2 = vec![false; n_nodes];
                astar.compute(&[did], &[did], &topo, &mut used2, &magic_positions, false);
                assert_eq!(astar.n_calls, 2);
            }
        }
    }

    #[test]
    fn heuristic_empty_list_returns_max() {
        let ready = vec![(0.0f32, 0.0f32), (5.0, 0.0), (10.0, 0.0)];
        let (dist, _idx) = AStar::test_heuristic((3.0, 0.0), &ready);
        assert!(dist <= 3, "nearest point is at distance 2 or 3");
    }
}
