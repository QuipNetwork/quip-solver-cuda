//! Host admission of a defects-static request.

use std::collections::VecDeque;

use quip_solver_core::ising_generators::defects::{DEFECTS, DEFECTS_SCHEMA};
use quip_solver_core::ising_generators::descriptor::Params;
use quip_solver_core::ising_generators::dipolar::{
    physical_status, quantize, Axis as DipolarAxis, Calibration, Entry, Geometry, Island,
    PhysicalStatus, Table,
};
use quip_solver_core::ising_generators::instance::Instance;
use quip_solver_core::ising_generators::square::{
    check_request, Axis, Boundary, Request as SquareRequest, SquareLattice,
};

use super::coefficients::check_integer_range;
use super::coefficients::{penalty_weight, schedule, Coefficients};
use super::error::{DipolarError, Evidence, MoveFault, MoveKind, Violations};
use super::request::Request;
use super::wire::{DIPOLAR_D, DIPOLAR_R2, DIPOLAR_SCALE, MAX_TESTED_SIDE};

fn on_border(side: u16, v: u32) -> bool {
    let width = u32::from(side) + 1;
    let (x, y) = (v % width, v / width);
    x == 0 || y == 0 || x == u32::from(side) || y == u32::from(side)
}

/// Whether `list` is strictly ascending.
fn ascending(list: &[u32]) -> bool {
    list.windows(2).all(|w| matches!(w, [a, b] if a < b))
}

/// The oracle table over the link midpoints of `lattice`.
fn oracle_table(lattice: &SquareLattice) -> Option<Table> {
    let width = u32::from(lattice.side()) + 1;
    let mut islands = Vec::new();
    for e in 0..lattice.link_count() {
        let link = lattice.link(e)?;
        let x = u16::try_from(link.tail % width).ok()?.checked_mul(2)?;
        let y = u16::try_from(link.tail / width).ok()?.checked_mul(2)?;
        islands.push(match link.axis {
            Axis::X => Island {
                x: x.checked_add(1)?,
                y,
                axis: DipolarAxis::PlusX,
                moment: 1,
            },
            Axis::Y => Island {
                x,
                y: y.checked_add(1)?,
                axis: DipolarAxis::PlusY,
                moment: 1,
            },
        });
    }
    let geometry = Geometry::new(islands, DIPOLAR_D, DIPOLAR_SCALE, DIPOLAR_R2).ok()?;
    let entries = quantize(&geometry).ok()?;
    Table::new(geometry, entries, Calibration::Oracle).ok()
}

fn request_error(why: &str) -> DipolarError {
    DipolarError::Request(why.to_owned())
}

fn admit_labels(side: u16, vertices: u32, labels: &[Option<i8>]) -> Result<(), DipolarError> {
    if labels.len() != vertices as usize {
        return Err(request_error("the labels are not one per vertex"));
    }
    for (v, label) in (0u32..).zip(labels) {
        match (on_border(side, v), label) {
            (true, None) | (false, Some(-2 | 0 | 2)) => {}
            (true, Some(_)) => return Err(request_error("a boundary vertex has a label")),
            (false, _) => return Err(request_error("an interior label is not -2, 0, or +2")),
        }
    }
    Ok(())
}

fn admit_positions(n: usize, positions: &[u32]) -> Result<(), DipolarError> {
    if positions.len() != n {
        return Err(request_error("the positions are not one per link"));
    }
    let mut link_of = vec![None; n];
    for (e, &p) in (0u32..).zip(positions) {
        match link_of.get_mut(p as usize) {
            Some(slot @ None) => *slot = Some(e),
            _ => {
                return Err(request_error(
                    "the positions are not a permutation of the nodes",
                ))
            }
        }
    }
    Ok(())
}

fn admit_obstacles(request: &Request, vertices: u32) -> Result<(), DipolarError> {
    if !ascending(&request.obstacles) {
        return Err(request_error("the obstacles are not strictly ascending"));
    }
    for &v in &request.obstacles {
        let zero = request.labels.get(v as usize) == Some(&Some(0));
        if v >= vertices || on_border(request.side, v) || !zero {
            return Err(request_error(
                "an obstacle is not an interior vertex with the label 0",
            ));
        }
    }
    Ok(())
}

fn admit_pins(lattice: &SquareLattice, request: &Request) -> Result<Vec<bool>, DipolarError> {
    if !ascending(&request.pins) {
        return Err(request_error("the pins are not strictly ascending"));
    }
    let mut pinned = vec![false; lattice.link_count() as usize];
    for &e in &request.pins {
        let boundary = lattice.link(e).is_some_and(|link| {
            on_border(request.side, link.tail) && on_border(request.side, link.head)
        });
        if !boundary {
            return Err(request_error("a pin is not a boundary link"));
        }
        pinned[e as usize] = true;
    }
    Ok(pinned)
}

fn keep_entries(
    lattice: &SquareLattice,
    table: &Table,
) -> Result<(Vec<Entry>, u64, u64), DipolarError> {
    let mut kept = Vec::new();
    let (mut dropped, mut kept_magnitude) = (0u64, 0u64);
    for entry in table.entries() {
        let magnitude = u64::from(entry.q.unsigned_abs());
        if share_vertex(lattice, entry.i, entry.j).ok_or(DipolarError::Overflow)? {
            kept.push(*entry);
            kept_magnitude = kept_magnitude
                .checked_add(magnitude)
                .ok_or(DipolarError::Overflow)?;
        } else {
            dropped = dropped
                .checked_add(magnitude)
                .ok_or(DipolarError::Overflow)?;
        }
    }
    Ok((kept, dropped, kept_magnitude))
}

fn neighbour_lists(n: usize, edges: &[(u32, u32)], couplings: &[i64]) -> Vec<Vec<(usize, i64)>> {
    let mut neighbours = vec![Vec::new(); n];
    for (&(a, b), &coupling) in edges.iter().zip(couplings) {
        neighbours[a as usize].push((b as usize, coupling));
        neighbours[b as usize].push((a as usize, coupling));
    }
    neighbours
}

/// Whether links `i` and `j` share a vertex.
fn share_vertex(lattice: &SquareLattice, i: u32, j: u32) -> Option<bool> {
    let (a, b) = (lattice.link(i)?, lattice.link(j)?);
    Some(
        [a.tail, a.head]
            .iter()
            .any(|v| *v == b.tail || *v == b.head),
    )
}

/// A validated request with its coefficients, ready to search.
#[derive(Debug)]
pub struct Problem {
    pub(super) lattice: SquareLattice,
    pub(super) request: Request,
    /// Per link.
    pub(super) pinned: Vec<bool>,
    /// The vertices a walk may start from: every vertex.
    pub(super) starts: Vec<u32>,
    pub(super) h: Vec<i64>,
    pub(super) edges: Vec<(u32, u32)>,
    pub(super) j: Vec<i64>,
    pub(super) offset: i64,
    /// `(neighbour, J)` of each node.
    pub(super) neighbours: Vec<Vec<(usize, i64)>>,
    pub(super) kept: Vec<Entry>,
    pub(super) weight: u64,
    pub(super) dropped: u64,
    pub(super) commitment: [u8; 32],
    pub(super) truncation_bound: u128,
    pub(super) status: PhysicalStatus,
    /// The inverse temperatures of the schedule, in 1 / milli.
    pub(super) beta: (f64, f64),
}

impl Problem {
    // CPU-13:1192-1202 keeps an unrepairable supplied state unchanged.
    pub(super) fn prepare_starts(&self, starts: &[Vec<i8>]) -> Result<Vec<Vec<i8>>, DipolarError> {
        starts
            .iter()
            .map(|start| match self.repair(start) {
                Ok(fixed) => Ok(fixed),
                Err(DipolarError::Infeasible(_)) => Ok(start.clone()),
                Err(other) => Err(other),
            })
            .collect()
    }

    /// Validate `request` and build its coefficients from the oracle table,
    /// as step 6 of the contract does.
    ///
    /// # Errors
    ///
    /// [`DipolarError::UntestedSide`] for a side above [`MAX_TESTED_SIDE`],
    /// [`DipolarError::Request`] for a malformed or infeasible request,
    /// [`DipolarError::Uncalibrated`] when `evidence` asks for a physical
    /// claim, because the table has the oracle calibration, and
    /// [`DipolarError::Overflow`] when the oracle table, the penalty weight,
    /// or a coefficient does not fit.
    // Preserve the CPU-13 admission order for source comparison.
    pub fn new(request: Request, evidence: Evidence) -> Result<Self, DipolarError> {
        if !(2..=MAX_TESTED_SIDE).contains(&request.side) {
            return Err(DipolarError::UntestedSide(request.side));
        }
        let lattice = SquareLattice::new(request.side, Boundary::Open)
            .map_err(|e| DipolarError::Request(e.to_string()))?;
        let (vertices, links) = (lattice.vertex_count(), lattice.link_count());
        let n = links as usize;
        admit_labels(request.side, vertices, &request.labels)?;
        admit_positions(n, &request.positions)?;
        admit_obstacles(&request, vertices)?;
        let pinned = admit_pins(&lattice, &request)?;
        let square = SquareRequest {
            charges: request.labels.clone(),
            fixed: request.pins.iter().map(|&e| (e, 1)).collect(),
            fields: Vec::new(),
        };
        check_request(&lattice, &square).map_err(|e| DipolarError::Request(e.to_string()))?;
        let table = oracle_table(&lattice).ok_or(DipolarError::Overflow)?;
        if evidence == Evidence::Physical && matches!(table.calibration(), Calibration::Oracle) {
            return Err(DipolarError::Uncalibrated);
        }
        let (kept, dropped, kept_magnitude) = keep_entries(&lattice, &table)?;
        let weight =
            penalty_weight(&request, links, kept_magnitude).ok_or(DipolarError::Overflow)?;
        let built =
            Coefficients::build(&lattice, &request, &kept, weight).ok_or(DipolarError::Overflow)?;
        let neighbours = neighbour_lists(n, &built.edges, &built.j);
        check_integer_range(&built.h, &built.j, built.offset)?;
        let beta = schedule(&kept, &request);
        let starts = (0..vertices).collect();
        Ok(Self {
            starts,
            status: physical_status(&table),
            truncation_bound: table.truncation_bound(),
            commitment: table.commitment(),
            lattice,
            request,
            pinned,
            h: built.h,
            edges: built.edges,
            j: built.j,
            offset: built.offset,
            neighbours,
            kept,
            weight,
            dropped,
            beta,
        })
    }

    /// The problem of a `quip/defects-static` revision 1 instance.
    ///
    /// The contract metadata check runs first. Then the request is read from
    /// kinds 4, 5, and 8, and validated by [`Problem::new`]. The stored
    /// weight, dropped magnitude, and table commitment must equal the rebuilt
    /// values, and the instance coefficients must equal the coefficients of
    /// the request.
    ///
    /// # Errors
    ///
    /// The first failed check.
    pub fn for_instance(
        params: &[u8],
        instance: &Instance,
        evidence: Evidence,
    ) -> Result<Self, DipolarError> {
        let parsed = Params::parse(DEFECTS_SCHEMA, params).map_err(|_| DipolarError::Params)?;
        parsed.check_bounds().map_err(|_| DipolarError::Params)?;
        if !(DEFECTS.check_metadata)(&parsed, instance) {
            return Err(DipolarError::Metadata("the contract metadata check fails"));
        }
        let (request, stored) = Request::from_instance(&parsed, instance)?;
        let problem = Self::new(request, evidence)?;
        if stored.commitment != problem.commitment {
            return Err(DipolarError::CalibrationMismatch);
        }
        if stored.weight != problem.weight || stored.dropped != problem.dropped {
            return Err(DipolarError::Metadata(
                "the weight or the dropped magnitude differs",
            ));
        }
        let same = instance
            .h()
            .iter()
            .map(|&v| i64::from(v))
            .eq(problem.h.iter().copied())
            && instance.edges() == problem.edges.as_slice()
            && instance
                .j()
                .iter()
                .map(|&v| i64::from(v))
                .eq(problem.j.iter().copied())
            && instance.offset_milli() == problem.offset;
        if !same {
            return Err(DipolarError::Coefficients);
        }
        Ok(problem)
    }

    /// The validated request.
    #[must_use]
    pub const fn request(&self) -> &Request {
        &self.request
    }

    /// The open lattice.
    #[must_use]
    pub const fn lattice(&self) -> &SquareLattice {
        &self.lattice
    }

    /// The number of nodes, one per link.
    #[must_use]
    pub fn nodes(&self) -> usize {
        self.h.len()
    }

    /// The fields in milli, in node order.
    #[must_use]
    pub fn h(&self) -> &[i64] {
        &self.h
    }

    /// The edges as dense node positions, ascending.
    #[must_use]
    pub fn edges(&self) -> &[(u32, u32)] {
        &self.edges
    }

    /// The couplings in milli, one per edge.
    #[must_use]
    pub fn j(&self) -> &[i64] {
        &self.j
    }

    /// The offset in milli.
    #[must_use]
    pub const fn offset(&self) -> i64 {
        self.offset
    }

    /// The penalty weight `U` in milli.
    #[must_use]
    pub const fn weight(&self) -> u64 {
        self.weight
    }

    /// The sum of `|q|` over the table entries that the layout drops.
    #[must_use]
    pub const fn dropped(&self) -> u64 {
        self.dropped
    }

    /// The table commitment, which names the calibration.
    #[must_use]
    pub const fn commitment(&self) -> [u8; 32] {
        self.commitment
    }

    /// The table bound on the pairs beyond `R2`, in units of `q`.
    #[must_use]
    pub const fn truncation_bound(&self) -> u128 {
        self.truncation_bound
    }

    /// What the table may claim about physics.
    #[must_use]
    pub const fn physical_status(&self) -> PhysicalStatus {
        self.status
    }

    /// The bound in milli on the rounding error of an energy difference
    /// between two states: each kept coupling is rounded by at most half a
    /// milli and its term changes by at most twice its value.
    #[must_use]
    pub fn rounding_bound_milli(&self) -> u64 {
        self.kept.len() as u64
    }

    fn check_spins(&self, spins: &[i8]) -> Result<(), DipolarError> {
        if spins.len() != self.nodes() || spins.iter().any(|&s| s != 1 && s != -1) {
            return Err(DipolarError::Spins);
        }
        Ok(())
    }

    /// The link spins of a node state.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Spins`] for a state of the wrong length or a value
    /// that is not `+1` or `-1`.
    pub fn link_spins(&self, spins: &[i8]) -> Result<Vec<i8>, DipolarError> {
        self.check_spins(spins)?;
        Ok(self
            .request
            .positions
            .iter()
            .map(|&p| spins[p as usize])
            .collect())
    }

    /// The charge of every vertex for link spins `links`.
    fn charges(&self, links: &[i8]) -> Vec<i32> {
        (0..self.lattice.vertex_count())
            .map(|v| {
                self.lattice
                    .incident(v)
                    .iter()
                    .map(|&(e, sign)| i32::from(sign) * i32::from(links[e as usize]))
                    .sum()
            })
            .collect()
    }

    /// The violated labels and pins of a node state.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Spins`] for a malformed state.
    pub fn violations(&self, spins: &[i8]) -> Result<Violations, DipolarError> {
        let links = self.link_spins(spins)?;
        Ok(self.link_violations(&links))
    }

    fn link_violations(&self, links: &[i8]) -> Violations {
        let charges = self.charges(links);
        let labels = charges
            .iter()
            .zip(&self.request.labels)
            .filter(|(&q, label)| label.is_some_and(|want| i32::from(want) != q))
            .count();
        let pins = self
            .request
            .pins
            .iter()
            .filter(|&&e| links[e as usize] != 1)
            .count();
        Violations {
            labels: u32::try_from(labels).unwrap_or(u32::MAX),
            pins: u32::try_from(pins).unwrap_or(u32::MAX),
        }
    }

    /// The instance energy of a node state, without the offset, recomputed
    /// from every coefficient with checked arithmetic.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Spins`] or [`DipolarError::Overflow`].
    pub fn energy(&self, spins: &[i8]) -> Result<i64, DipolarError> {
        self.check_spins(spins)?;
        let mut total = 0i64;
        for (&h, &s) in self.h.iter().zip(spins) {
            total = total
                .checked_add(h * i64::from(s))
                .ok_or(DipolarError::Overflow)?;
        }
        for (&(a, b), &j) in self.edges.iter().zip(&self.j) {
            let pair = i64::from(spins[a as usize]) * i64::from(spins[b as usize]);
            total = total
                .checked_add(j.checked_mul(pair).ok_or(DipolarError::Overflow)?)
                .ok_or(DipolarError::Overflow)?;
        }
        Ok(total)
    }

    /// The physical energy of a node state in milli: the kept couplings and
    /// the field, without any penalty, from the table directly.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Spins`] or [`DipolarError::Overflow`].
    pub fn physical_energy(&self, spins: &[i8]) -> Result<i64, DipolarError> {
        let links = self.link_spins(spins)?;
        let mut total = 0i64;
        for entry in &self.kept {
            let pair = i64::from(links[entry.i as usize]) * i64::from(links[entry.j as usize]);
            total = total
                .checked_add(i64::from(entry.q) * pair)
                .ok_or(DipolarError::Overflow)?;
        }
        for (e, &s) in (0u32..).zip(&links) {
            let field = self.field_of(e);
            total = total
                .checked_sub(i64::from(field) * i64::from(s))
                .ok_or(DipolarError::Overflow)?;
        }
        Ok(total)
    }

    fn field_of(&self, e: u32) -> i32 {
        match self.lattice.link(e).map(|link| link.axis) {
            Some(Axis::X) => self.request.field_x,
            _ => self.request.field_y,
        }
    }

    /// The tail and head of link `e` in the orientation of spin `s`.
    fn oriented(&self, e: u32, s: i8) -> Option<(u32, u32)> {
        let link = self.lattice.link(e)?;
        Some(if s == 1 {
            (link.tail, link.head)
        } else {
            (link.head, link.tail)
        })
    }

    fn free(&self, v: u32) -> bool {
        self.request.labels.get(v as usize) == Some(&None)
    }

    /// Check a move against a node state. A move is a list of link ids that
    /// forms a directed walk in the current orientation. It must be a simple
    /// directed cycle, or a simple directed path between two free vertices.
    /// It may not flip a pin.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Spins`] for a malformed state, and
    /// [`DipolarError::Move`] with the first fault of the move.
    pub fn check_move(&self, spins: &[i8], links: &[u32]) -> Result<MoveKind, DipolarError> {
        let state = self.link_spins(spins)?;
        self.check_links(&state, links).map_err(DipolarError::Move)
    }

    fn check_links(&self, state: &[i8], links: &[u32]) -> Result<MoveKind, MoveFault> {
        let count = self.lattice.link_count();
        let first = *links.first().ok_or(MoveFault::Empty)?;
        self.mark_links(links, count)?;
        let (start, at, visited) = self.follow_links(state, links, first)?;
        self.classify_ends(start, at, &visited)
    }

    fn mark_links(&self, links: &[u32], count: u32) -> Result<(), MoveFault> {
        if links.len() > count as usize {
            return Err(MoveFault::TooLong);
        }
        let mut used = vec![false; count as usize];
        for &e in links {
            let slot = used.get_mut(e as usize).ok_or(MoveFault::UnknownLink(e))?;
            if *slot {
                return Err(MoveFault::RepeatedLink(e));
            }
            *slot = true;
            if self.pinned[e as usize] {
                return Err(MoveFault::Pinned(e));
            }
        }
        Ok(())
    }

    fn follow_links(
        &self,
        state: &[i8],
        links: &[u32],
        first: u32,
    ) -> Result<(u32, u32, Vec<bool>), MoveFault> {
        let orient = |e: u32| {
            self.oriented(e, state[e as usize])
                .ok_or(MoveFault::UnknownLink(e))
        };
        let (start, _) = orient(first)?;
        let mut visited = vec![false; self.lattice.vertex_count() as usize];
        let mut at = start;
        for &e in links {
            let (from, to) = orient(e)?;
            if from != at {
                return Err(if to == at {
                    MoveFault::NotDirected(e)
                } else {
                    MoveFault::NotAdjacent(e)
                });
            }
            if visited[at as usize] {
                return Err(MoveFault::RepeatedVertex(at));
            }
            visited[at as usize] = true;
            at = to;
        }
        Ok((start, at, visited))
    }

    fn classify_ends(&self, start: u32, at: u32, visited: &[bool]) -> Result<MoveKind, MoveFault> {
        if at == start {
            return Ok(MoveKind::Loop);
        }
        if visited[at as usize] {
            return Err(MoveFault::RepeatedVertex(at));
        }
        for v in [start, at] {
            if !self.free(v) {
                return Err(MoveFault::ChargeChanged(v));
            }
        }
        Ok(MoveKind::String)
    }

    /// The node of link `e`.
    pub(super) fn node(&self, e: u32) -> usize {
        self.request.positions[e as usize] as usize
    }

    /// Propose a bounded move: a random directed walk from a random vertex.
    /// The walk never takes a pinned link. It stops at the first closed cycle,
    /// or at the first
    /// directed path between two free vertices, and it gives up after as many
    /// steps as the lattice has links or at a vertex with no way out.
    pub fn propose(&self, state: &State, rng: &mut Rng) -> Option<Vec<u32>> {
        if state.spins.len() != self.nodes() {
            return None;
        }
        let vertices = self.lattice.vertex_count() as usize;
        let v0 = *self.starts.get(rng.index(self.starts.len().max(1)))?;
        let mut index: Vec<Option<usize>> = vec![None; vertices];
        let mut path = vec![v0];
        let mut links: Vec<u32> = Vec::new();
        index[v0 as usize] = Some(0);
        let mut first_free = self.free(v0).then_some(0usize);
        let mut out = Vec::with_capacity(4);
        while links.len() < self.lattice.link_count() as usize {
            let u = *path.last()?;
            out.clear();
            for &(e, _) in self.lattice.incident(u) {
                let s = state.spins[self.node(e)];
                let (from, to) = self.oriented(e, s)?;
                if from == u && !self.pinned[e as usize] {
                    out.push((e, to));
                }
            }
            if out.is_empty() {
                return None;
            }
            let (e, w) = out[rng.index(out.len())];
            links.push(e);
            if let Some(k) = index[w as usize] {
                return Some(links.split_off(k));
            }
            index[w as usize] = Some(path.len());
            path.push(w);
            if self.free(w) {
                match first_free {
                    Some(k) => return Some(links.split_off(k)),
                    None => first_free = Some(path.len() - 1),
                }
            }
        }
        None
    }

    /// The shortest directed path of non-pinned links from `v`, forward
    /// along out-links or backward along in-links, to a vertex that `target`
    /// accepts.
    fn bfs(
        &self,
        links: &[i8],
        v: u32,
        forward: bool,
        target: &dyn Fn(u32) -> bool,
    ) -> Option<Vec<u32>> {
        let vertices = self.lattice.vertex_count() as usize;
        let mut via: Vec<Option<(u32, u32)>> = vec![None; vertices];
        let mut seen = vec![false; vertices];
        seen[v as usize] = true;
        let mut queue = VecDeque::from([v]);
        while let Some(u) = queue.pop_front() {
            for &(e, _) in self.lattice.incident(u) {
                if self.pinned[e as usize] {
                    continue;
                }
                let (from, to) = self.oriented(e, links[e as usize])?;
                let next = match (forward, from == u) {
                    (true, true) => to,
                    (false, false) if to == u => from,
                    _ => continue,
                };
                if seen[next as usize] {
                    continue;
                }
                seen[next as usize] = true;
                via[next as usize] = Some((u, e));
                if target(next) {
                    let mut path = Vec::new();
                    let mut at = next;
                    while let Some((prev, link)) = via[at as usize] {
                        path.push(link);
                        at = prev;
                    }
                    return Some(path);
                }
                queue.push_back(next);
            }
        }
        None
    }

    /// A feasible state near `spins`: every pin is set to `+1`, then each
    /// wrong label is fixed by flipping one shortest directed path to a
    /// vertex with the opposite error, or else to a free vertex. The result
    /// is checked directly.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Spins`] for a malformed state, and
    /// [`DipolarError::Infeasible`] when no path fixes a label.
    pub fn repair(&self, spins: &[i8]) -> Result<Vec<i8>, DipolarError> {
        let mut links = self.link_spins(spins)?;
        for &e in &self.request.pins {
            links[e as usize] = 1;
        }
        let rounds = links.len() * 4 + 4;
        for _ in 0..rounds {
            let charges = self.charges(&links);
            let error = |v: u32| -> i32 {
                self.request.labels[v as usize]
                    .map_or(0, |want| charges[v as usize] - i32::from(want))
            };
            let Some(v) = (0..self.lattice.vertex_count()).find(|&v| error(v) != 0) else {
                return self.finish_repair(&links);
            };
            // A deficit gains in-links along a path out of `v`, a surplus
            // loses them along a path into `v`.
            let forward = error(v) < 0;
            let opposite = |w: u32| if forward { error(w) > 0 } else { error(w) < 0 };
            let either = |w: u32| opposite(w) || self.free(w);
            let path = self
                .bfs(&links, v, forward, &opposite)
                .or_else(|| self.bfs(&links, v, forward, &either));
            let Some(path) = path else {
                return Err(DipolarError::Infeasible(self.link_violations(&links)));
            };
            for e in path {
                links[e as usize] = -links[e as usize];
            }
        }
        Err(DipolarError::Infeasible(self.link_violations(&links)))
    }

    fn finish_repair(&self, links: &[i8]) -> Result<Vec<i8>, DipolarError> {
        let violations = self.link_violations(links);
        if !violations.feasible() {
            return Err(DipolarError::Infeasible(violations));
        }
        let mut spins = vec![0i8; self.nodes()];
        for (e, &s) in links.iter().enumerate() {
            spins[self.node(u32::try_from(e).map_err(|_| DipolarError::Overflow)?)] = s;
        }
        Ok(spins)
    }

    /// The feasible start of a search read: the reference state, with every
    /// link spin `+1`, repaired by paths between opposite labels.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Infeasible`] when the repair fails.
    pub fn start_state(&self) -> Result<Vec<i8>, DipolarError> {
        self.repair(&vec![1; self.nodes()])
    }

    /// The checks of a returned state: the full score, the direct
    /// constraints, and the physical energy from the table.
    pub(super) fn checked_final(&self, spins: &[i8], energy: i64) -> Result<(), DipolarError> {
        let full = self.energy(spins)?;
        if full != energy {
            return Err(DipolarError::ScoreMismatch {
                incremental: energy,
                full,
            });
        }
        let violations = self.violations(spins)?;
        if !violations.feasible() {
            return Err(DipolarError::Infeasible(violations));
        }
        let physical = self.physical_energy(spins)?;
        let shifted = energy
            .checked_add(self.offset)
            .ok_or(DipolarError::Overflow)?;
        if physical != shifted {
            return Err(DipolarError::ScoreMismatch {
                incremental: shifted,
                full: physical,
            });
        }
        Ok(())
    }
}

/// A search state: the node spins, the local field of each node, and the
/// instance energy without the offset.
#[derive(Clone, Debug)]
pub struct State {
    spins: Vec<i8>,
    field: Vec<i64>,
    score: i64,
}

impl State {
    /// The state of `spins` on `problem`, with its fields and score.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Spins`] or [`DipolarError::Overflow`].
    pub fn new(problem: &Problem, spins: &[i8]) -> Result<Self, DipolarError> {
        let score = problem.energy(spins)?;
        let mut field = problem.h.clone();
        for (&(a, b), &j) in problem.edges.iter().zip(&problem.j) {
            let (a, b) = (a as usize, b as usize);
            field[a] = field[a]
                .checked_add(j * i64::from(spins[b]))
                .ok_or(DipolarError::Overflow)?;
            field[b] = field[b]
                .checked_add(j * i64::from(spins[a]))
                .ok_or(DipolarError::Overflow)?;
        }
        Ok(Self {
            spins: spins.to_vec(),
            field,
            score,
        })
    }

    /// The node spins.
    #[must_use]
    pub fn spins(&self) -> &[i8] {
        &self.spins
    }

    /// The incremental score: the instance energy without the offset.
    #[must_use]
    pub const fn score(&self) -> i64 {
        self.score
    }

    /// The exact change of the score when the links of `links` flip.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Spins`] if the state does not match `problem`,
    /// [`DipolarError::Overflow`], or [`DipolarError::Move`] for an unknown or
    /// repeated link.
    pub fn delta(&self, problem: &Problem, links: &[u32]) -> Result<i64, DipolarError> {
        if self.spins.len() != problem.nodes() || self.field.len() != problem.nodes() {
            return Err(DipolarError::Spins);
        }
        let mut flipped = vec![false; self.spins.len()];
        for &e in links {
            let node = *problem
                .request
                .positions
                .get(e as usize)
                .ok_or(DipolarError::Move(MoveFault::UnknownLink(e)))?;
            let slot = flipped.get_mut(node as usize).ok_or(DipolarError::Spins)?;
            if *slot {
                return Err(DipolarError::Move(MoveFault::RepeatedLink(e)));
            }
            *slot = true;
        }
        let mut delta = 0i64;
        for (i, _) in flipped.iter().enumerate().filter(|(_, &f)| f) {
            let s = i64::from(self.spins[i]);
            delta = delta
                .checked_sub(
                    self.field[i]
                        .checked_mul(2 * s)
                        .ok_or(DipolarError::Overflow)?,
                )
                .ok_or(DipolarError::Overflow)?;
            // A coupling with both ends flipped does not change.
            for &(k, j) in &problem.neighbours[i] {
                if k > i && flipped[k] {
                    let pair = j * s * i64::from(self.spins[k]);
                    delta = delta
                        .checked_add(pair.checked_mul(4).ok_or(DipolarError::Overflow)?)
                        .ok_or(DipolarError::Overflow)?;
                }
            }
        }
        Ok(delta)
    }

    /// Flip the links of `links` and update the fields and the score.
    ///
    /// # Errors
    ///
    /// [`DipolarError::Overflow`], or [`DipolarError::Move`] for an unknown
    /// link.
    pub fn apply(&mut self, problem: &Problem, links: &[u32]) -> Result<i64, DipolarError> {
        let delta = self.delta(problem, links)?;
        for &e in links {
            let i = problem.node(e);
            self.spins[i] = -self.spins[i];
            let now = i64::from(self.spins[i]);
            for &(k, j) in &problem.neighbours[i] {
                self.field[k] = self.field[k]
                    .checked_add(2 * j * now)
                    .ok_or(DipolarError::Overflow)?;
            }
        }
        self.score = self
            .score
            .checked_add(delta)
            .ok_or(DipolarError::Overflow)?;
        Ok(delta)
    }
}

/// `SplitMix64` proposal randomness, independent of instance nonces.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    /// Start a reproducible stream.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn index(&mut self, count: usize) -> usize {
        usize::try_from(self.next() % u64::try_from(count).expect("bounded lattice"))
            .expect("bounded index")
    }
}
