//! Pivot-schedule helpers. Correctness does not depend on the schedule — any
//! pivot order performs exact elimination — but the schedule decides how many
//! columns get inactivated, and that decides the size of the dense block.
//!
//! The one graph algorithm in the crate lives here: when the lightest active
//! rows have weight two, RFC 6330 §5.4.2.2 breaks the tie by the *largest
//! connected component* of the graph whose nodes are active columns and whose
//! edges are the weight-2 rows. Pivoting inside the biggest component keeps the
//! peel going longest and holds the inactivation count down.

use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Reverse;

/// `parent` entry of a column outside the current edge set.
const UNVISITED: u32 = u32::MAX;

/// Incremental union-find and lazy max-heap state for the weight-two
/// tie-break.
///
/// The column-indexed arrays grow once and are cleared selectively via
/// `touched`, so steady-state solves reuse existing capacities without
/// allocating. Weight-2 rows are queued with [`Self::push_edge_row`] and
/// folded into the union-find forest on demand in
/// [`Self::largest_component_edge`].
///
/// Each heap entry stores `(component_size, Reverse(comp_edge), root)` where
/// `comp_edge` is the minimum row index seen in that component for
/// deterministic tie-breaking. Under `Hybrid` peeling, weight-1 elimination
/// runs to exhaustion before each weight-2 query, so any non-active column
/// collapses its entire connected component; checking root activity and
/// representative-edge liveness lazily when inspecting the heap top filters out
/// stale merges and peeled components without per-step rebuilds.
pub(crate) struct Components {
    /// Union-find parent, [`UNVISITED`] outside the current edge set.
    parent: Vec<u32>,
    /// Node count of the component rooted here; meaningful at roots only.
    size: Vec<u32>,
    /// Minimum row index seen in the component rooted here; meaningful at
    /// roots only.
    comp_edge: Vec<u32>,
    /// Distinct endpoints initialized in the current solve, for sparse reset.
    touched: Vec<u32>,
    /// Weight-2 candidate rows queued since the previous query.
    pending_rows: Vec<u32>,
    /// Lazy max-heap of `(size, Reverse(comp_edge), root)`.
    heap: BinaryHeap<(u32, Reverse<u32>, u32)>,
}

impl Components {
    /// Creates an empty component tracker with no allocated storage.
    pub(crate) const fn new() -> Self {
        Self {
            parent: Vec::new(),
            size: Vec::new(),
            comp_edge: Vec::new(),
            touched: Vec::new(),
            pending_rows: Vec::new(),
            heap: BinaryHeap::new(),
        }
    }

    /// Resets the component tracker for a solve over `cols` columns while
    /// retaining all buffer capacities.
    pub(crate) fn reset(&mut self, cols: usize) {
        if self.parent.len() < cols {
            self.parent.resize(cols, UNVISITED);
            self.size.resize(cols, 0);
            self.comp_edge.resize(cols, 0);
        }
        for &node in &self.touched {
            self.parent[node as usize] = UNVISITED;
        }
        self.touched.clear();
        self.pending_rows.clear();
        self.heap.clear();
    }

    /// Queues a weight-2 row index to be folded into the component forest
    /// on the next [`Self::largest_component_edge`] query.
    pub(crate) fn push_edge_row(&mut self, row: u32) {
        self.pending_rows.push(row);
    }

    /// Folds queued weight-2 rows into the union-find forest and returns the
    /// representative row index of the largest live connected component (ties
    /// broken toward the lowest row index), or `None` if no live weight-2
    /// component remains.
    ///
    /// Relies on the caller's peeling invariant: once any column of a
    /// weight-2 component leaves the active set, weight-1 peeling cascades
    /// through the whole component before the next weight-2 query, so checking
    /// root activity and representative-edge weight accurately filters dead
    /// components.
    pub(crate) fn largest_component_edge<F, A, W>(
        &mut self,
        mut edge_endpoints: F,
        mut is_col_active: A,
        mut is_row_weight2: W,
    ) -> Option<usize>
    where
        F: FnMut(u32) -> Option<(u32, u32)>,
        A: FnMut(u32) -> bool,
        W: FnMut(u32) -> bool,
    {
        let mut idx = 0;
        while idx < self.pending_rows.len() {
            let row = self.pending_rows[idx];
            idx += 1;
            if !is_row_weight2(row) {
                continue;
            }
            let Some((a, b)) = edge_endpoints(row) else {
                continue;
            };
            debug_assert_ne!(a, b);
            debug_assert!(is_col_active(a) && is_col_active(b));

            for node in [a, b] {
                let node_idx = node as usize;
                if self.parent[node_idx] == UNVISITED {
                    self.parent[node_idx] = node;
                    self.size[node_idx] = 1;
                    self.comp_edge[node_idx] = row;
                    self.touched.push(node);
                }
            }

            let ra = find(&mut self.parent, a);
            let rb = find(&mut self.parent, b);
            if ra == rb {
                let root = ra as usize;
                if row < self.comp_edge[root] {
                    self.comp_edge[root] = row;
                    self.heap.push((self.size[root], Reverse(row), ra));
                }
            } else {
                let (ra, rb) = (ra as usize, rb as usize);
                // Union by size: the partition and component sizes are
                // independent of which root wins, and hanging the smaller tree
                // under the larger keeps find paths short without a rank array.
                let (big, small) = if self.size[ra] >= self.size[rb] {
                    (ra, rb)
                } else {
                    (rb, ra)
                };
                self.parent[small] = big as u32;
                self.size[big] += self.size[small];
                let edge = self.comp_edge[big].min(self.comp_edge[small]).min(row);
                self.comp_edge[big] = edge;
                self.heap.push((self.size[big], Reverse(edge), big as u32));
            }
        }
        self.pending_rows.clear();

        while let Some((sz, Reverse(edge_row), root)) = self.heap.peek().copied() {
            let root_idx = root as usize;
            // In Hybrid peeling, an active root guarantees the entire component
            // remains active; stale entries (superseded roots, outdated sizes
            // or representative edges, and peeled components) are popped lazily.
            if self.parent[root_idx] != root
                || self.size[root_idx] != sz
                || self.comp_edge[root_idx] != edge_row
                || !is_col_active(root)
                || !is_row_weight2(edge_row)
            {
                self.heap.pop();
                continue;
            }
            return Some(edge_row as usize);
        }
        None
    }
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let grandparent = parent[parent[x as usize] as usize];
        parent[x as usize] = grandparent;
        x = grandparent;
    }
    x
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    fn query(
        comp: &mut Components,
        edges: &[Option<(u32, u32)>],
        active: &[bool],
        weight2: &[bool],
    ) -> Option<usize> {
        comp.largest_component_edge(
            |r| edges[r as usize],
            |c| active[c as usize],
            |r| weight2[r as usize],
        )
    }

    #[test]
    fn empty_pending_rows_returns_none() {
        let mut comp = Components::new();
        assert_eq!(
            comp.largest_component_edge(|_| None, |_| true, |_| true),
            None
        );

        comp.reset(0);
        assert_eq!(
            comp.largest_component_edge(|_| None, |_| true, |_| true),
            None
        );

        comp.reset(6);
        assert_eq!(
            comp.largest_component_edge(|_| None, |_| true, |_| true),
            None
        );
    }

    #[test]
    fn incremental_merges_select_largest_and_break_ties_by_row_index() {
        let edges = [
            Some((0, 1)),
            Some((2, 3)),
            Some((4, 5)),
            Some((5, 6)),
            Some((1, 2)),
        ];
        let mut active = vec![true; 7];
        let mut weight2 = vec![true; edges.len()];

        let mut comp = Components::new();
        comp.reset(7);
        for row in 0..4u32 {
            comp.push_edge_row(row);
        }

        // Component {4, 5, 6} (size 3) beats {0, 1} and {2, 3} (size 2).
        assert_eq!(query(&mut comp, &edges, &active, &weight2), Some(2));
        // Querying again without graph mutations is idempotent.
        assert_eq!(query(&mut comp, &edges, &active, &weight2), Some(2));

        // Merging {0, 1} and {2, 3} via row 4 forms a size-4 component.
        comp.push_edge_row(4);
        assert_eq!(query(&mut comp, &edges, &active, &weight2), Some(0));

        // Peel {0, 1, 2, 3}; {4, 5, 6} (size 3) becomes the largest live component.
        active[0..4].fill(false);
        weight2[0] = false;
        weight2[1] = false;
        weight2[4] = false;
        assert_eq!(query(&mut comp, &edges, &active, &weight2), Some(2));

        // Peel {4, 5, 6}; no live components remain.
        active[4..7].fill(false);
        weight2[2] = false;
        weight2[3] = false;
        assert_eq!(query(&mut comp, &edges, &active, &weight2), None);
    }

    #[test]
    fn merge_smaller_into_larger_and_path_halving() {
        let edges = [
            Some((0, 1)),
            Some((1, 2)),
            Some((3, 4)),
            Some((4, 0)),
            Some((5, 6)),
            Some((7, 8)),
            Some((6, 8)),
            Some((8, 4)),
            Some((9, 10)),
        ];
        let mut active = vec![true; 11];
        let mut weight2 = vec![true; edges.len()];

        let mut comp = Components::new();
        comp.reset(11);
        for row in 0..edges.len() as u32 {
            comp.push_edge_row(row);
        }

        // {0..=8} merges to size 9 with min row 0, beating {9, 10} of size 2.
        assert_eq!(query(&mut comp, &edges, &active, &weight2), Some(0));

        // Peel the size-9 component; {9, 10} remains.
        active[0..9].fill(false);
        weight2[0..8].fill(false);
        assert_eq!(query(&mut comp, &edges, &active, &weight2), Some(8));
    }

    #[test]
    fn chord_and_parallel_edges_update_min_row_deterministically() {
        let mut edges = vec![None; 21];
        edges[2] = Some((0, 2));
        edges[5] = Some((3, 4));
        edges[6] = Some((4, 5));
        edges[10] = Some((0, 1));
        edges[11] = Some((1, 2));
        edges[20] = Some((0, 1));

        let mut active = vec![true; 6];
        let mut weight2 = vec![true; edges.len()];

        let mut comp = Components::new();
        comp.reset(6);
        for row in [10u32, 11, 5, 6] {
            comp.push_edge_row(row);
        }

        // Equal size-3 components break the tie toward lower row index 5 < 10.
        assert_eq!(query(&mut comp, &edges, &active, &weight2), Some(5));

        // Chord row 2 lowers {0, 1, 2}'s min edge to 2 < 5; parallel row 20 does not.
        comp.push_edge_row(2);
        comp.push_edge_row(20);
        assert_eq!(query(&mut comp, &edges, &active, &weight2), Some(2));

        // Peel {0, 1, 2}; {3, 4, 5} remains despite stale heap entries for root 0.
        active[0..3].fill(false);
        for row in [2usize, 10, 11, 20] {
            weight2[row] = false;
        }
        assert_eq!(query(&mut comp, &edges, &active, &weight2), Some(5));
    }

    #[test]
    fn stale_rows_and_none_endpoints_are_skipped() {
        let edges = [Some((0, 1)), None, Some((2, 3)), Some((4, 5)), Some((3, 4))];
        let active = vec![true; 6];
        let mut weight2 = vec![false, true, true, true, false];

        let mut comp = Components::new();
        comp.reset(6);
        for row in 0..edges.len() as u32 {
            comp.push_edge_row(row);
        }

        // Rows 0 and 4 are non-weight-2 (so {2,3} and {4,5} stay separate), and
        // row 1 yields None; live size-2 components tie toward row 2.
        assert_eq!(query(&mut comp, &edges, &active, &weight2), Some(2));

        // Removing the representative edges from weight-2 clears the heap.
        weight2[2] = false;
        weight2[3] = false;
        assert_eq!(query(&mut comp, &edges, &active, &weight2), None);
    }

    #[test]
    fn dead_peeled_component_skipped_via_is_col_active() {
        let edges = [Some((0, 1)), Some((1, 2)), Some((3, 4))];
        let mut active = vec![true; 5];
        let mut weight2 = vec![true; 3];

        let mut comp = Components::new();
        comp.reset(5);
        for row in 0..3u32 {
            comp.push_edge_row(row);
        }
        assert_eq!(query(&mut comp, &edges, &active, &weight2), Some(0));

        // Peeling {0, 1, 2} leaves {3, 4} as the largest live component.
        active[0..3].fill(false);
        weight2[0] = false;
        weight2[1] = false;
        assert_eq!(query(&mut comp, &edges, &active, &weight2), Some(2));

        active[3..5].fill(false);
        weight2[2] = false;
        assert_eq!(query(&mut comp, &edges, &active, &weight2), None);
    }

    #[test]
    fn reset_cleans_touched_and_reuses_storage() {
        let solve1_edges = [Some((0, 1)), Some((1, 5)), Some((5, 6)), Some((6, 7))];
        let active = vec![true; 16];
        let weight2 = vec![true; 4];

        let mut comp = Components::new();
        comp.reset(8);
        for row in 0..solve1_edges.len() as u32 {
            comp.push_edge_row(row);
        }
        assert_eq!(query(&mut comp, &solve1_edges, &active, &weight2), Some(0));

        let parent_cap = comp.parent.capacity();
        let size_cap = comp.size.capacity();
        let comp_edge_cap = comp.comp_edge.capacity();
        let touched_cap = comp.touched.capacity();
        let pending_cap = comp.pending_rows.capacity();
        let heap_cap = comp.heap.capacity();

        // Queue an extra row before reset to verify pending_rows is cleared too.
        comp.push_edge_row(0);
        comp.reset(8);

        assert!(comp.parent.iter().all(|&p| p == UNVISITED));
        assert_eq!(comp.touched, [] as [u32; 0]);
        assert_eq!(comp.pending_rows, [] as [u32; 0]);
        assert!(comp.heap.is_empty());

        // Solve 2 reuses 0, 1 and touches previously untouched 2, 3, 4.
        let solve2_edges = [Some((0, 1)), Some((2, 3)), Some((3, 4))];
        for row in 0..solve2_edges.len() as u32 {
            comp.push_edge_row(row);
        }
        assert_eq!(query(&mut comp, &solve2_edges, &active, &weight2), Some(1));

        assert_eq!(comp.parent.capacity(), parent_cap);
        assert_eq!(comp.size.capacity(), size_cap);
        assert_eq!(comp.comp_edge.capacity(), comp_edge_cap);
        assert_eq!(comp.touched.capacity(), touched_cap);
        assert_eq!(comp.pending_rows.capacity(), pending_cap);
        assert_eq!(comp.heap.capacity(), heap_cap);

        // Shrinking reset clears all touched nodes (including >= new cols), and
        // growing reset extends storage cleanly.
        comp.reset(4);
        assert!(comp.parent.iter().all(|&p| p == UNVISITED));
        comp.reset(16);
        assert_eq!(comp.parent.len(), 16);
        assert_eq!(comp.size.len(), 16);
        assert_eq!(comp.comp_edge.len(), 16);
        assert!(comp.parent.iter().all(|&p| p == UNVISITED));

        let solve3_edges = [Some((14, 15))];
        comp.push_edge_row(0);
        assert_eq!(query(&mut comp, &solve3_edges, &active, &weight2), Some(0));
    }
}
