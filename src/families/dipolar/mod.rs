//! Batched CUDA string and loop search for `quip/defects-static` revision 1.
//!
//! The family puts one dipolar island on each link of an open square
//! lattice. A state is feasible when every labeled vertex has its requested
//! charge and every pinned link has spin `+1`. The instance energy of a
//! feasible state is its physical energy: the kept dipolar couplings and the
//! field. The family has no research solver, so this module is a new search.
//!
//! A move flips a set of links that keeps every requested constraint:
//!
//! - a **loop** is a directed cycle in the current orientation, so every
//!   vertex on it keeps its charge;
//! - a **string** is a directed path between two free boundary vertices, so
//!   only free vertices change charge.
//!
//! A move is a list of canonical link ids of the open lattice. No move flips a
//! pinned link. A move may pass through an obstacle: an obstacle is a vertex
//! with the label 0, and a loop or a string keeps the charge of every vertex it
//! passes through. Obstacles constrain only the route evidence of the family.
//! [`Problem::check_move`] checks every move directly before the search scores
//! it.
//!
//! Each replica keeps the local field of every node and updates the full score
//! of the instance with admitted integer ranges. At the end of each read it
//! recomputes the score from the coefficients and compares the two. Every
//! coefficient is an integer in milli, so acceptance compares exact integers.
//! The dipolar table rounds each kept coupling by at most half a milli, so two
//! states can trade places by at most one milli for each kept coupling. An
//! improvement within that bound is reported as not resolved.
//!
//! Host rules are ported from CPU-13 ec84be8a31f24c722c83e4701efb1bf877a5a2f7,
//! src/families/dipolar_search.rs:439-1030, 1135-1160, 1235-1470.
//! The table has the oracle calibration. It supports analytic fixtures and
//! code tests only. A request for a physical claim fails with
//! [`DipolarError::Uncalibrated`] until a calibrated record exists.

mod admission;
mod capture;
mod coefficients;
mod device;
mod error;
mod limits;
mod request;
mod wire;

pub use admission::{Problem, Rng, State};
pub use capture::{Proposal, Replica, Run, ValidationError};
pub use coefficients::{check_integer_range, read_seed};
pub use device::{DipolarDevice, DipolarSampler, CUDA_DIPOLAR_IDENTITY};
pub use error::{DipolarError, Evidence, MoveFault, MoveKind, Violations};
pub use limits::{Schedule, MAX_LINKS, MAX_PROPOSALS, MAX_REPLICAS};
pub use request::Request;
pub use wire::{DIPOLAR_POLICY, MAX_TESTED_SIDE};

#[cfg(test)]
use capture::{check_proposal, check_replay, validate_capture, DeviceCapture, ProposalEvidence};
#[cfg(test)]
use device::run_batch;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use quip_solver_core::ising_generators::square::{Boundary, SquareLattice};
    use quip_solver_core::Sampler;

    use super::*;

    fn problem() -> Problem {
        let mut labels = vec![None; 9];
        labels[4] = Some(0);
        Problem::new(
            Request {
                side: 2,
                labels,
                positions: (0..12).collect(),
                obstacles: vec![4],
                pins: vec![0],
                field_x: 0,
                field_y: 0,
            },
            Evidence::Analytic,
        )
        .unwrap()
    }

    #[test]
    fn admission_checks_kernel_arrays_independently_of_side() {
        let schedule = Schedule::default();
        let mut p = problem();
        assert!(p.request.side <= MAX_TESTED_SIDE);
        p.h.resize(25, 0);
        assert!(matches!(
            p.admit(&schedule, 1, usize::MAX),
            Err(DipolarError::Request(_))
        ));

        let mut p = problem();
        p.lattice = SquareLattice::new(4, Boundary::Open).unwrap();
        assert!(p.request.side <= MAX_TESTED_SIDE);
        assert_eq!(p.nodes(), 12);
        assert!(matches!(
            p.admit(&schedule, 1, usize::MAX),
            Err(DipolarError::Request(_))
        ));
    }

    #[test]
    fn replay_and_proposal_mismatches_are_device_errors() {
        let p = problem();
        let start = p.start_state().unwrap();
        let mut other = start.clone();
        other[0] = -other[0];
        let best = (p.energy(&start).unwrap(), start.clone());
        for (terminal, spins) in [(&other, &start), (&start, &other)] {
            assert!(matches!(
                check_replay(terminal, &start, spins, &best),
                Err(DipolarError::Device(_))
            ));
        }
        for (spins, accepted) in [(&start, 2), (&other, 0), (&start, 1)] {
            assert!(matches!(
                check_proposal(
                    &p,
                    &ProposalEvidence {
                        current: &start,
                        links: &[],
                        spins,
                        len: 0,
                        max_move: 24,
                        accepted,
                        score: best.0,
                    },
                ),
                Err(DipolarError::Device(_))
            ));
        }
    }

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn an_unrepairable_start_keeps_the_other_gpu_replicas() {
        let mut p = problem();
        let good = p.start_state().unwrap();
        // Block every repair path at the centre to exercise CPU-13:1197-1200.
        // Revision-1 generation only pins boundary links, so use a host fixture.
        for &(e, _) in p.lattice.incident(4) {
            p.pinned[e as usize] = true;
        }
        let mut bad = good.clone();
        let e = p.lattice.incident(4)[0].0;
        bad[p.node(e)] *= -1;
        assert!(matches!(p.repair(&bad), Err(DipolarError::Infeasible(_))));
        let starts = vec![good.clone(), bad.clone(), good];
        let mut device = DipolarDevice::open(0, p).unwrap();
        let run = device.run(&starts, &Schedule::default(), 7).unwrap();
        assert_eq!(run.reads.len(), 3);
        for r in [0, 2] {
            assert!(run.reads[r].error.is_none());
            assert_eq!(run.reads[r].seed, read_seed(7, r as u64));
            assert_eq!(run.reads[r].trace.len(), 256);
        }
        let read = &run.reads[1];
        assert_eq!(read.spins, bad);
        assert_eq!(read.terminal, bad);
        assert_eq!(read.start, bad);
        assert_eq!(read.supplied, bad);
        assert!(read.trace.is_empty());
        assert!(!read.resolved);
        assert!(!read.feasible);
        assert!(read.error.is_none());
        assert_eq!(read.energy, device.problem().energy(&bad));
        assert_eq!(read.physical_energy, device.problem().physical_energy(&bad));
    }

    #[test]
    fn warm_start_preparation_finishes_before_opening_device() {
        let mut p = problem();
        let mut bad = p.start_state().unwrap();
        for &(e, _) in p.lattice.incident(4) {
            p.pinned[e as usize] = true;
        }
        let e = p.lattice.incident(4)[0].0;
        bad[p.node(e)] *= -1;
        let run = run_batch(p, usize::MAX, &[bad.clone()], &Schedule::default(), 7).unwrap();
        assert_eq!(run.reads.len(), 1);
        assert_eq!(run.reads[0].spins, bad);
        assert!(!run.reads[0].feasible);
        assert!(run.reads[0].trace.is_empty());
        assert!(run.reads[0].error.is_none());
        assert_eq!(run.device_seconds.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            run_batch(
                problem(),
                usize::MAX,
                &[vec![0; 12]],
                &Schedule::default(),
                7
            )
            .unwrap_err(),
            DipolarError::Spins
        );
    }

    #[test]
    fn info_logging_keeps_one_summary_and_debug_keeps_proposals() {
        use std::io::Write;
        use std::sync::Mutex;

        #[derive(Clone)]
        struct Writer(Arc<Mutex<Vec<u8>>>);
        impl Write for Writer {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let p = problem();
        let start = p.start_state().unwrap();
        let score = p.energy(&start).unwrap();
        let capture = DeviceCapture {
            finals: start.clone(),
            scores: vec![score],
            terminal: start.clone(),
            terminal_scores: vec![score],
            raw: start.clone(),
            raw_scores: vec![score],
            moves: vec![-1; MAX_LINKS],
            lengths: vec![0],
            accepted: vec![0],
        };
        let starts = vec![start];
        let (reads, _) = validate_capture(
            &p,
            &starts,
            &starts,
            &Schedule {
                proposals: 1,
                ..Schedule::default()
            },
            7,
            &capture,
        )
        .unwrap();
        let run = Run {
            seed: 7,
            reads,
            setup_seconds: 0.1,
            device_seconds: 0.2,
            validation_seconds: 0.3,
        };
        for level in [tracing::Level::INFO, tracing::Level::DEBUG] {
            let bytes = Arc::new(Mutex::new(Vec::new()));
            let writer = Writer(Arc::clone(&bytes));
            let subscriber = tracing_subscriber::fmt()
                .without_time()
                .with_ansi(false)
                .with_max_level(level)
                .with_writer(move || writer.clone())
                .finish();
            tracing::subscriber::with_default(subscriber, || run.log());
            let text = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
            assert_eq!(
                text.lines().filter(|line| line.contains(" INFO ")).count(),
                1
            );
            assert!(text.contains("seed=7"));
            assert!(text.contains("setup_seconds=0.1"));
            assert!(text.contains("errors=0"));
            assert!(text.contains("infeasible=0"));
            assert_eq!(text.contains("Proposal {"), level == tracing::Level::DEBUG);
            assert_eq!(text.contains("spins:"), level == tracing::Level::DEBUG);
        }
    }

    #[test]
    fn shared_configuration_keeps_evidence_and_physical_admission() {
        let sampler = DipolarSampler::new(0);
        sampler.apply_config("num_sweeps = 64\nevidence = 'physical'");
        assert_eq!(*sampler.evidence.read().unwrap(), Ok(Evidence::Physical));
        assert_eq!(
            Problem::new(problem().request, Evidence::Physical).err(),
            Some(DipolarError::Uncalibrated)
        );
        sampler.apply_config("num_sweeps = 64");
        assert_eq!(*sampler.evidence.read().unwrap(), Ok(Evidence::Analytic));
        sampler.apply_config("evidence = 'unknown'");
        assert!(sampler.evidence.read().unwrap().is_err());
    }

    #[test]
    fn corrupt_device_output_keeps_every_state_and_replica_failure() {
        let p = problem();
        let start = p.start_state().unwrap();
        let score = p.energy(&start).unwrap();
        // Valid first replica, malformed second replica. Both must survive capture.
        let mut states = [start.clone(), start.clone()].concat();
        states[12] = 0;
        let capture = DeviceCapture {
            finals: states.clone(),
            scores: vec![score, score],
            terminal: states.clone(),
            terminal_scores: vec![score, score],
            raw: states.clone(),
            raw_scores: vec![score, score],
            moves: vec![-1; 2 * MAX_LINKS],
            lengths: vec![0, 0],
            accepted: vec![0, 0],
        };
        let starts = vec![start; 2];
        let (reads, _) = validate_capture(
            &p,
            &starts,
            &starts,
            &Schedule {
                proposals: 1,
                ..Schedule::default()
            },
            2,
            &capture,
        )
        .unwrap();
        assert_eq!(reads.len(), 2);
        assert!(reads[0].error.is_none());
        let error = reads[1].error.as_ref().unwrap();
        assert_eq!(error.replica, 1);
        assert_eq!(error.proposal, Some(0));
        assert_eq!(reads[1].trace[0].spins, states[12..]);
        assert_eq!(reads[1].spins, states[12..]);
        assert_eq!(reads[1].terminal, states[12..]);
        assert_eq!(reads[1].energy, Err(DipolarError::Spins));
        assert_eq!(reads[1].trace[0].host_energy, Err(DipolarError::Spins));
        assert!(reads[1].trace[0].error.is_some());
    }
}
