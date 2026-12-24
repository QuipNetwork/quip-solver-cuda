//! Bounded residual network for the certified flow baseline.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::FlowError;

/// An arc of a [`ResidualNetwork`], as [`ResidualNetwork::add_arc`] returns it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArcId(u32);

/// The optimality certificate of a solved network.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Certificate {
    /// The total cost of the flow.
    pub cost: i64,
    /// A node potential that gives every residual arc a nonnegative reduced
    /// cost.
    pub potentials: Vec<i64>,
    /// The number of shortest-path augmentations.
    pub augmentations: u64,
}

/// An infeasibility certificate: a set of nodes whose supply exceeds the
/// capacity of the arcs that leave it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    /// The nodes of the set, ascending.
    pub nodes: Vec<u32>,
    /// The sum of their supplies: the net flow that must leave the set.
    pub required: i64,
    /// The total capacity of the arcs from the set to the other nodes.
    pub capacity: i64,
}

/// The result of [`ResidualNetwork::solve`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Solved {
    /// A feasible flow of minimum cost.
    Optimal(Certificate),
    /// No feasible flow exists.
    Infeasible(Cut),
}

/// A residual network with bounded integral capacities and integer costs.
/// Each arc is stored with its reverse: arc `2k` and arc `2k + 1`.
#[derive(Clone, Debug)]
pub struct ResidualNetwork {
    head: Vec<u32>,
    cap: Vec<u32>,
    cost: Vec<i64>,
    out: Vec<Vec<u32>>,
    supply: Vec<i64>,
}

/// The sentinel of an unreached node or an empty predecessor.
const NONE: u32 = u32::MAX;

fn balanced(supply: &[i64]) -> Result<(), FlowError> {
    let total = supply
        .iter()
        .try_fold(0_i64, |acc, &s| acc.checked_add(s))
        .ok_or(FlowError::Overflow)?;
    if total != 0 {
        return Err(FlowError::Unbalanced);
    }
    Ok(())
}

impl ResidualNetwork {
    /// A network of `nodes` nodes with no arcs and no supply.
    ///
    /// # Errors
    ///
    /// [`FlowError::Overflow`] when `nodes` does not fit `u32`, and when
    /// `nodes` is `u32::MAX`. That value is the unreached-node sentinel, so
    /// the network rejects it even though it fits `u32`.
    pub fn new(nodes: usize) -> Result<Self, FlowError> {
        if u32::try_from(nodes).map_or(true, |n| n == NONE) {
            return Err(FlowError::Overflow);
        }
        Ok(Self {
            head: Vec::new(),
            cap: Vec::new(),
            cost: Vec::new(),
            out: vec![Vec::new(); nodes],
            supply: vec![0; nodes],
        })
    }

    /// The number of nodes.
    #[must_use]
    pub fn nodes(&self) -> usize {
        self.out.len()
    }

    /// The number of arcs, not counting reverses.
    #[must_use]
    pub fn arcs(&self) -> usize {
        self.head.len() / 2
    }

    /// Add an arc from `tail` to `head` with `capacity` and a cost per unit.
    ///
    /// # Errors
    ///
    /// [`FlowError::NodeOutOfRange`] for an unknown node and
    /// [`FlowError::Overflow`] when the arc count or the negated cost does
    /// not fit.
    pub fn add_arc(
        &mut self,
        tail: u32,
        head: u32,
        capacity: u32,
        cost: i64,
    ) -> Result<ArcId, FlowError> {
        let nodes = self.out.len();
        if tail as usize >= nodes || head as usize >= nodes {
            return Err(FlowError::NodeOutOfRange);
        }
        let k = u32::try_from(self.head.len()).map_err(|_| FlowError::Overflow)?;
        if k.checked_add(2).is_none_or(|end| end == NONE) {
            return Err(FlowError::Overflow);
        }
        let back = cost.checked_neg().ok_or(FlowError::Overflow)?;
        self.head.extend([head, tail]);
        self.cap.extend([capacity, 0]);
        self.cost.extend([cost, back]);
        self.out[tail as usize].push(k);
        self.out[head as usize].push(k + 1);
        Ok(ArcId(k / 2))
    }

    /// Add `amount` to the supply of `node`: the net flow that must leave
    /// it. A negative supply is a demand.
    ///
    /// # Errors
    ///
    /// [`FlowError::NodeOutOfRange`] or [`FlowError::Overflow`].
    pub fn add_supply(&mut self, node: u32, amount: i64) -> Result<(), FlowError> {
        let slot = self
            .supply
            .get_mut(node as usize)
            .ok_or(FlowError::NodeOutOfRange)?;
        *slot = slot.checked_add(amount).ok_or(FlowError::Overflow)?;
        Ok(())
    }

    /// The flow on `arc`.
    #[must_use]
    pub fn flow(&self, arc: ArcId) -> u32 {
        self.cap.get(arc.0 as usize * 2 + 1).copied().unwrap_or(0)
    }

    /// The tail of directed residual arc `k`.
    fn tail(&self, k: usize) -> u32 {
        self.head[k ^ 1]
    }

    /// Solve for a minimum-cost flow that meets every supply. The network
    /// must carry no flow yet. `cancelled` runs before each augmentation, and
    /// a `true` stops the solve.
    ///
    /// # Errors
    ///
    /// [`FlowError::Unbalanced`], [`FlowError::Overflow`],
    /// [`FlowError::Cancelled`], or [`FlowError::Certificate`] when a result
    /// fails its own check.
    pub fn solve(&mut self, cancelled: &mut dyn FnMut() -> bool) -> Result<Solved, FlowError> {
        balanced(&self.supply)?;
        let mut excess = self.supply.clone();
        self.saturate_negative(&mut excess)?;
        let mut potentials = vec![0_i64; self.out.len()];
        let mut dist = vec![i64::MAX; self.out.len()];
        let mut prev = vec![NONE; self.out.len()];
        let mut augmentations = 0_u64;
        let mut heap = BinaryHeap::new();
        while excess.iter().any(|&x| x > 0) {
            if cancelled() {
                return Err(FlowError::Cancelled);
            }
            let Some(target) =
                self.shortest_path(&excess, &potentials, &mut dist, &mut prev, &mut heap)?
            else {
                return self.cut(&dist).map(Solved::Infeasible);
            };
            self.augment(target, &mut potentials, &dist, &prev, &mut excess)?;
            augmentations += 1;
        }
        let cost = self.certify(&potentials)?;
        Ok(Solved::Optimal(Certificate {
            cost,
            potentials,
            augmentations,
        }))
    }

    fn saturate_negative(&mut self, excess: &mut [i64]) -> Result<(), FlowError> {
        // Saturate every arc of negative cost, so that every residual arc
        // starts with a nonnegative cost and the potentials can start at 0.
        for k in (0..self.head.len()).step_by(2) {
            if self.cost[k] < 0 && self.cap[k] > 0 {
                let units = self.cap[k];
                self.cap[k] = 0;
                self.cap[k + 1] = self.cap[k + 1]
                    .checked_add(units)
                    .ok_or(FlowError::Overflow)?;
                let (tail, head) = (self.tail(k) as usize, self.head[k] as usize);
                excess[tail] = excess[tail]
                    .checked_sub(i64::from(units))
                    .ok_or(FlowError::Overflow)?;
                excess[head] = excess[head]
                    .checked_add(i64::from(units))
                    .ok_or(FlowError::Overflow)?;
            }
        }
        Ok(())
    }

    fn shortest_path(
        &self,
        excess: &[i64],
        potentials: &[i64],
        dist: &mut [i64],
        prev: &mut [u32],
        heap: &mut BinaryHeap<Reverse<(i64, usize)>>,
    ) -> Result<Option<usize>, FlowError> {
        dist.fill(i64::MAX);
        prev.fill(NONE);
        heap.clear();
        for (v, &x) in excess.iter().enumerate() {
            if x > 0 {
                dist[v] = 0;
                heap.push(Reverse((0_i64, v)));
            }
        }
        while let Some(Reverse((d, u))) = heap.pop() {
            if d > dist[u] {
                continue;
            }
            if excess[u] < 0 {
                return Ok(Some(u));
            }
            self.relax(u, d, potentials, dist, prev, heap)?;
        }
        Ok(None)
    }

    fn relax(
        &self,
        u: usize,
        d: i64,
        potentials: &[i64],
        dist: &mut [i64],
        prev: &mut [u32],
        heap: &mut BinaryHeap<Reverse<(i64, usize)>>,
    ) -> Result<(), FlowError> {
        for &k in &self.out[u] {
            let k = k as usize;
            if self.cap[k] == 0 {
                continue;
            }
            let v = self.head[k] as usize;
            let step = self.cost[k]
                .checked_add(potentials[u])
                .and_then(|c| c.checked_sub(potentials[v]))
                .ok_or(FlowError::Overflow)?;
            let nd = d.checked_add(step).ok_or(FlowError::Overflow)?;
            if nd < dist[v] {
                dist[v] = nd;
                prev[v] = u32::try_from(k).map_err(|_| FlowError::Overflow)?;
                heap.push(Reverse((nd, v)));
            }
        }
        Ok(())
    }

    fn augment(
        &mut self,
        target: usize,
        potentials: &mut [i64],
        dist: &[i64],
        prev: &[u32],
        excess: &mut [i64],
    ) -> Result<(), FlowError> {
        let reach = dist[target];
        for (p, &d) in potentials.iter_mut().zip(dist) {
            *p = p.checked_add(d.min(reach)).ok_or(FlowError::Overflow)?;
        }
        // Walk back to the source of the path for the bottleneck.
        let mut units = u32::MAX;
        let mut v = target;
        while prev[v] != NONE {
            let k = prev[v] as usize;
            units = units.min(self.cap[k]);
            v = self.tail(k) as usize;
        }
        let source = v;
        let room = |x: i64| u32::try_from(x).unwrap_or(u32::MAX);
        let deficit = excess[target].checked_neg().ok_or(FlowError::Overflow)?;
        units = units.min(room(excess[source])).min(room(deficit));
        let mut v = target;
        while prev[v] != NONE {
            let k = prev[v] as usize;
            self.cap[k] -= units;
            self.cap[k ^ 1] = self.cap[k ^ 1]
                .checked_add(units)
                .ok_or(FlowError::Overflow)?;
            v = self.tail(k) as usize;
        }
        excess[source] -= i64::from(units);
        excess[target] += i64::from(units);
        Ok(())
    }

    /// The cut of the nodes that `dist` reached, checked to prove
    /// infeasibility.
    fn cut(&self, dist: &[i64]) -> Result<Cut, FlowError> {
        let inside: Vec<bool> = dist.iter().map(|&d| d != i64::MAX).collect();
        let nodes: Vec<u32> = (0_u32..)
            .zip(&inside)
            .filter_map(|(v, &is)| is.then_some(v))
            .collect();
        let (required, capacity) = self.cut_balance(&inside)?;
        if required <= capacity {
            return Err(FlowError::Certificate(
                "the cut does not prove infeasibility",
            ));
        }
        Ok(Cut {
            nodes,
            required,
            capacity,
        })
    }

    /// The supply of the nodes marked in `inside`, and the total capacity of
    /// the arcs from them to the other nodes. A set whose supply exceeds the
    /// capacity proves that no feasible flow exists.
    ///
    /// # Errors
    ///
    /// [`FlowError::NodeOutOfRange`] when `inside` is not one entry per
    /// node, and [`FlowError::Overflow`].
    pub fn cut_balance(&self, inside: &[bool]) -> Result<(i64, i64), FlowError> {
        if inside.len() != self.out.len() {
            return Err(FlowError::NodeOutOfRange);
        }
        let mut required = 0_i64;
        for (&s, &is) in self.supply.iter().zip(inside) {
            if is {
                required = required.checked_add(s).ok_or(FlowError::Overflow)?;
            }
        }
        let mut capacity = 0_i64;
        for k in (0..self.head.len()).step_by(2) {
            let (tail, head) = (self.tail(k) as usize, self.head[k] as usize);
            if inside[tail] && !inside[head] {
                let full = i64::from(self.cap[k]) + i64::from(self.cap[k + 1]);
                capacity = capacity.checked_add(full).ok_or(FlowError::Overflow)?;
            }
        }
        Ok((required, capacity))
    }

    /// Check the current flow against `potentials` and return its cost: every
    /// node sends out exactly its supply, and every residual arc has a
    /// nonnegative reduced cost, which proves the flow has the least cost.
    ///
    /// # Errors
    ///
    /// [`FlowError::Certificate`] when a check fails, and
    /// [`FlowError::Overflow`].
    pub fn certify(&self, potentials: &[i64]) -> Result<i64, FlowError> {
        if potentials.len() != self.out.len() {
            return Err(FlowError::Certificate("not one potential per node"));
        }
        let mut net = vec![0_i64; self.out.len()];
        let mut cost = 0_i64;
        for k in (0..self.head.len()).step_by(2) {
            let flow = i64::from(self.cap[k + 1]);
            let (tail, head) = (self.tail(k) as usize, self.head[k] as usize);
            net[tail] = net[tail].checked_add(flow).ok_or(FlowError::Overflow)?;
            net[head] = net[head].checked_sub(flow).ok_or(FlowError::Overflow)?;
            cost = flow
                .checked_mul(self.cost[k])
                .and_then(|c| c.checked_add(cost))
                .ok_or(FlowError::Overflow)?;
        }
        if net != self.supply {
            return Err(FlowError::Certificate("a supply is not met"));
        }
        for k in 0..self.head.len() {
            if self.cap[k] == 0 {
                continue;
            }
            let reduced = i128::from(self.cost[k]) + i128::from(potentials[self.tail(k) as usize])
                - i128::from(potentials[self.head[k] as usize]);
            if reduced < 0 {
                return Err(FlowError::Certificate(
                    "a residual arc has a negative reduced cost",
                ));
            }
        }
        Ok(cost)
    }
}

#[cfg(test)]
mod tests {
    use super::{FlowError, ResidualNetwork, Solved};
    use proptest::prelude::*;
    use proptest::test_runner::{Config, FileFailurePersistence};

    fn quiet() -> Config {
        Config::with_failure_persistence(FileFailurePersistence::Off)
    }

    fn forward_arcs(net: &ResidualNetwork) -> Vec<(u32, usize, usize, i64)> {
        (0..net.head.len())
            .step_by(2)
            .map(|index| {
                assert_eq!(net.cap[index + 1], 0);
                (
                    net.cap[index],
                    usize::try_from(net.tail(index)).expect("node"),
                    usize::try_from(net.head[index]).expect("node"),
                    net.cost[index],
                )
            })
            .collect()
    }

    fn min_feasible(net: &ResidualNetwork) -> Option<i64> {
        let arcs = forward_arcs(net);
        let mut flow = vec![0_u32; arcs.len()];
        let mut best = None;
        search(&arcs, &net.supply, net.nodes(), &mut flow, 0, &mut best);
        best
    }

    fn search(
        arcs: &[(u32, usize, usize, i64)],
        supply: &[i64],
        nodes: usize,
        flow: &mut [u32],
        index: usize,
        best: &mut Option<i64>,
    ) {
        if index == arcs.len() {
            let mut balance = vec![0_i64; nodes];
            let mut cost = 0_i64;
            for (&amount, &(_, tail, head, arc_cost)) in flow.iter().zip(arcs) {
                let units = i64::from(amount);
                balance[tail] += units;
                balance[head] -= units;
                cost += units * arc_cost;
            }
            if balance == supply {
                *best = Some(best.map_or(cost, |old| old.min(cost)));
            }
            return;
        }
        for amount in 0..=arcs[index].0 {
            flow[index] = amount;
            search(arcs, supply, nodes, flow, index + 1, best);
        }
    }

    fn assert_certificate(net: &ResidualNetwork) {
        let expected = min_feasible(net);
        let mut solved = net.clone();
        let result = solved.solve(&mut || false).expect("small network");
        match (expected, result) {
            (Some(cost), Solved::Optimal(cert)) => {
                assert_eq!(cert.cost, cost);
                assert_eq!(solved.certify(&cert.potentials).expect("certificate"), cost);
            }
            (None, Solved::Infeasible(cut)) => assert!(cut.required > cut.capacity),
            (expected, result) => panic!("expected {expected:?}, solver returned {result:?}"),
        }
    }

    fn small_network() -> impl Strategy<Value = ResidualNetwork> {
        (1usize..4).prop_flat_map(|nodes| {
            (
                Just(nodes),
                prop::collection::vec((0..nodes, 0u32..=2, -4i64..=4), 0..4),
                prop::collection::vec(-2i64..=2, nodes.saturating_sub(1)),
            )
                .prop_map(move |(nodes, arcs, prefix)| {
                    let sum: i64 = prefix.iter().sum();
                    let mut supply = prefix;
                    supply.push(sum.checked_neg().expect("supply sum fits"));
                    let mut net = ResidualNetwork::new(nodes).expect("node count");
                    if nodes >= 2 {
                        for (tail, capacity, cost) in arcs {
                            let head = (tail + 1) % nodes;
                            net.add_arc(
                                u32::try_from(tail).expect("tail"),
                                u32::try_from(head).expect("head"),
                                capacity,
                                cost,
                            )
                            .expect("arc");
                        }
                    }
                    for (node, amount) in supply.into_iter().enumerate() {
                        net.add_supply(u32::try_from(node).expect("node"), amount)
                            .expect("supply");
                    }
                    net
                })
        })
    }

    proptest! {
        #![proptest_config(quiet())]
        #[test]
        fn residual_certificates_match_exhaustive_flows(net in small_network()) {
            assert_certificate(&net);
        }
    }

    #[test]
    fn parallel_arcs_prefer_the_lower_cost() {
        let mut net = ResidualNetwork::new(2).unwrap();
        net.add_arc(0, 1, 2, 3).unwrap();
        net.add_arc(0, 1, 2, 1).unwrap();
        net.add_supply(0, 3).unwrap();
        net.add_supply(1, -3).unwrap();
        assert_certificate(&net);
    }

    #[test]
    fn unmet_capacity_is_an_infeasible_cut() {
        let mut net = ResidualNetwork::new(2).unwrap();
        net.add_arc(0, 1, 1, 4).unwrap();
        net.add_supply(0, 2).unwrap();
        net.add_supply(1, -2).unwrap();
        assert_certificate(&net);
    }

    #[test]
    fn certify_rejects_a_bad_certificate() {
        let net = ResidualNetwork::new(2).unwrap();
        assert!(matches!(net.certify(&[0]), Err(FlowError::Certificate(_))));
        assert_eq!(net.certify(&[0, 0]).unwrap(), 0);
        let mut unmet = ResidualNetwork::new(2).unwrap();
        unmet.add_supply(0, 1).unwrap();
        unmet.add_supply(1, -1).unwrap();
        assert!(matches!(
            unmet.certify(&[0, 0]),
            Err(FlowError::Certificate(_))
        ));
        let mut reduced = ResidualNetwork::new(2).unwrap();
        reduced.add_arc(0, 1, 1, 0).unwrap();
        assert!(matches!(
            reduced.certify(&[0, 1]),
            Err(FlowError::Certificate(_))
        ));
    }

    #[test]
    fn cancellation_stops_the_solve() {
        let mut net = ResidualNetwork::new(2).unwrap();
        net.add_arc(0, 1, 1, 1).unwrap();
        net.add_supply(0, 1).unwrap();
        net.add_supply(1, -1).unwrap();
        assert!(matches!(net.solve(&mut || true), Err(FlowError::Cancelled)));
    }

    #[test]
    fn arithmetic_limits_return_overflow() {
        assert!(matches!(
            ResidualNetwork::new(usize::try_from(u32::MAX).unwrap()),
            Err(FlowError::Overflow)
        ));
        let mut net = ResidualNetwork::new(1).unwrap();
        net.add_supply(0, i64::MAX).unwrap();
        assert!(matches!(net.add_supply(0, 1), Err(FlowError::Overflow)));
        let mut net = ResidualNetwork::new(2).unwrap();
        assert!(matches!(
            net.add_arc(0, 1, 1, i64::MIN),
            Err(FlowError::Overflow)
        ));
    }
}
