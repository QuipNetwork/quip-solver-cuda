//! Portable little-endian real-valued Ising model files.

use crate::IsingGraph;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// A real-valued Ising graph and its constant energy term.
#[derive(Clone, Debug)]
pub struct RealModel {
    /// Fields, couplings and undirected edges.
    pub graph: IsingGraph,
    /// Constant energy term, independent of the spins.
    pub offset: f64,
}

/// A model file error, including the input or output path.
#[derive(Debug, Error)]
#[error("model file {path}: {message}")]
pub struct ModelFileError {
    path: PathBuf,
    message: String,
}

/// Read a version 1 `.qmodel` file.
///
/// # Errors
/// Returns a path-bearing error for I/O failures or invalid model data.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use quip_solver_cuda::model_file::{read_model, write_model, RealModel};
/// use quip_solver_cuda::IsingGraph;
///
/// let model = RealModel {
///     graph: IsingGraph::new(vec![0.5, -0.25], vec![1.0], vec![(0, 1)]),
///     offset: -1.0,
/// };
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("roundtrip.qmodel");
/// write_model(&path, &model)?;
/// let restored = read_model(&path)?;
/// assert_eq!(restored.graph.h, model.graph.h);
/// assert_eq!(restored.graph.j, model.graph.j);
/// assert_eq!(restored.offset.to_bits(), model.offset.to_bits());
/// # Ok(())
/// # }
/// ```
pub fn read_model(path: &Path) -> Result<RealModel, ModelFileError> {
    let bytes = std::fs::read(path).map_err(|e| file_error(path, e))?;
    parse_model(&bytes).map_err(|e| file_error(path, e))
}

fn file_error(path: &Path, message: impl std::fmt::Display) -> ModelFileError {
    ModelFileError {
        path: path.to_owned(),
        message: message.to_string(),
    }
}

fn take<const N: usize>(bytes: &mut &[u8]) -> Result<[u8; N], String> {
    let value = bytes.get(..N).ok_or("truncated model")?;
    let value = value.try_into().map_err(|_| "truncated model")?;
    *bytes = &bytes[N..];
    Ok(value)
}

fn triangle(n: usize) -> Option<usize> {
    n.checked_mul(n.saturating_sub(1)).map(|v| v / 2)
}

struct ModelHeader {
    dense: bool,
    nodes: usize,
    couplers: usize,
    offset: f64,
}

fn parse_header(bytes: &mut &[u8]) -> Result<ModelHeader, String> {
    if &take::<4>(bytes)? != b"QMDL" {
        return Err("invalid magic".into());
    }
    if u32::from_le_bytes(take(bytes)?) != 1 {
        return Err("unsupported version".into());
    }
    let flags = u32::from_le_bytes(take(bytes)?);
    if flags & !1 != 0 {
        return Err("unknown flags".into());
    }
    let dense = flags & 1 != 0;
    let nodes =
        usize::try_from(u64::from_le_bytes(take(bytes)?)).map_err(|_| "node count overflow")?;
    let couplers =
        usize::try_from(u64::from_le_bytes(take(bytes)?)).map_err(|_| "coupler count overflow")?;
    let offset = f64::from_le_bytes(take(bytes)?);
    if dense && triangle(nodes) != Some(couplers) {
        return Err("dense coupler count mismatch".into());
    }
    Ok(ModelHeader {
        dense,
        nodes,
        couplers,
        offset,
    })
}

fn payload_len(nodes: usize, couplers: usize, dense: bool) -> Result<usize, String> {
    nodes
        .checked_mul(8)
        .and_then(|h| {
            couplers
                .checked_mul(if dense { 8 } else { 16 })
                .and_then(|j| h.checked_add(j))
        })
        .ok_or_else(|| "model size overflow".to_owned())
}

fn read_fields(bytes: &mut &[u8], nodes: usize) -> Result<Vec<f64>, String> {
    let mut h = Vec::with_capacity(nodes);
    for _ in 0..nodes {
        h.push(f64::from_le_bytes(take(bytes)?));
    }
    Ok(h)
}

struct EdgeList {
    edges: Vec<(usize, usize)>,
    j: Vec<f64>,
}

fn read_dense_edges(bytes: &mut &[u8], nodes: usize, couplers: usize) -> Result<EdgeList, String> {
    let mut edges = Vec::with_capacity(couplers);
    let mut j = Vec::with_capacity(couplers);
    for u in 0..nodes {
        for v in u + 1..nodes {
            edges.push((u, v));
            j.push(f64::from_le_bytes(take(bytes)?));
        }
    }
    Ok(EdgeList { edges, j })
}

fn read_sparse_edges(bytes: &mut &[u8], couplers: usize) -> Result<EdgeList, String> {
    let mut edges = Vec::with_capacity(couplers);
    let mut j = Vec::with_capacity(couplers);
    for _ in 0..couplers {
        let u = u32::from_le_bytes(take(bytes)?) as usize;
        let v = u32::from_le_bytes(take(bytes)?) as usize;
        edges.push((u, v));
        j.push(f64::from_le_bytes(take(bytes)?));
    }
    Ok(EdgeList { edges, j })
}

fn parse_model(mut bytes: &[u8]) -> Result<RealModel, String> {
    let header = parse_header(&mut bytes)?;
    let expected = payload_len(header.nodes, header.couplers, header.dense)?;
    if bytes.len() != expected {
        return Err("truncated model or trailing data".into());
    }
    let h = read_fields(&mut bytes, header.nodes)?;
    let listed = if header.dense {
        read_dense_edges(&mut bytes, header.nodes, header.couplers)?
    } else {
        read_sparse_edges(&mut bytes, header.couplers)?
    };
    let model = RealModel {
        graph: IsingGraph::new(h, listed.j, listed.edges),
        offset: header.offset,
    };
    validate_model(&model)?;
    Ok(model)
}

fn validate_model(model: &RealModel) -> Result<(), String> {
    let graph = &model.graph;
    if graph.j.len() != graph.edges.len() {
        return Err("coupler count mismatch".into());
    }
    if !model.offset.is_finite() || graph.h.iter().chain(&graph.j).any(|v| !v.is_finite()) {
        return Err("non-finite coefficient or offset".into());
    }
    for &(u, v) in graph.edges.iter() {
        if u >= v || v >= graph.h.len() || u32::try_from(v).is_err() {
            return Err(format!(
                "invalid sparse edge ({u}, {v}), expected i < j < n within u32"
            ));
        }
    }
    Ok(())
}

/// Write a version 1 `.qmodel` file, using dense storage for a complete upper triangle.
///
/// # Errors
/// Returns a path-bearing error for I/O failures or invalid model data.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use quip_solver_cuda::model_file::{read_model, write_model, RealModel};
/// use quip_solver_cuda::IsingGraph;
///
/// let model = RealModel {
///     graph: IsingGraph::new(vec![0.5, -0.25], vec![1.0], vec![(0, 1)]),
///     offset: -1.0,
/// };
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("roundtrip.qmodel");
/// write_model(&path, &model)?;
/// let restored = read_model(&path)?;
/// assert_eq!(restored.graph.edges, model.graph.edges);
/// assert_eq!(restored.offset.to_bits(), model.offset.to_bits());
/// # Ok(())
/// # }
/// ```
pub fn write_model(path: &Path, model: &RealModel) -> Result<(), ModelFileError> {
    validate_model(model).map_err(|e| file_error(path, e))?;
    write_valid_model(path, model).map_err(|e| file_error(path, e))
}

fn dense_upper_triangle(graph: &crate::IsingGraph) -> bool {
    let n = graph.h.len();
    triangle(n) == Some(graph.j.len())
        && graph
            .edges
            .iter()
            .copied()
            .eq((0..n).flat_map(|u| (u + 1..n).map(move |v| (u, v))))
}

fn write_qmdl_header(
    out: &mut impl std::io::Write,
    n: usize,
    couplers: usize,
    dense: bool,
    offset: f64,
) -> std::io::Result<()> {
    out.write_all(b"QMDL")?;
    out.write_all(&1_u32.to_le_bytes())?;
    out.write_all(&u32::from(dense).to_le_bytes())?;
    out.write_all(&(n as u64).to_le_bytes())?;
    out.write_all(&(couplers as u64).to_le_bytes())?;
    out.write_all(&offset.to_le_bytes())
}

fn write_couplers(
    out: &mut impl std::io::Write,
    graph: &crate::IsingGraph,
    dense: bool,
) -> std::io::Result<()> {
    for (&(u, v), j) in graph.edges.iter().zip(&graph.j) {
        if !dense {
            let u = u32::try_from(u).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "edge endpoint does not fit u32",
                )
            })?;
            let v = u32::try_from(v).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "edge endpoint does not fit u32",
                )
            })?;
            out.write_all(&u.to_le_bytes())?;
            out.write_all(&v.to_le_bytes())?;
        }
        out.write_all(&j.to_le_bytes())?;
    }
    Ok(())
}

fn write_valid_model(path: &Path, model: &RealModel) -> std::io::Result<()> {
    use std::io::Write as _;
    let graph = &model.graph;
    let dense = dense_upper_triangle(graph);
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    write_qmdl_header(&mut out, graph.h.len(), graph.j.len(), dense, model.offset)?;
    for h in &graph.h {
        out.write_all(&h.to_le_bytes())?;
    }
    write_couplers(&mut out, graph, dense)?;
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use proptest::test_runner::{Config as ProptestConfig, FileFailurePersistence};

    fn model(dense: bool) -> RealModel {
        RealModel {
            graph: IsingGraph::new(
                vec![0.5, -0.125, std::f64::consts::PI],
                if dense {
                    vec![0.25, -0.75, 2.0]
                } else {
                    vec![0.25, 2.0]
                },
                if dense {
                    vec![(0, 1), (0, 2), (1, 2)]
                } else {
                    vec![(0, 1), (1, 2)]
                },
            ),
            offset: -1.25,
        }
    }

    #[test]
    fn model_file_round_trips_sparse_and_dense() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("roundtrip.qmodel");
        for dense in [false, true] {
            let original = model(dense);
            write_model(&path, &original).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            assert_eq!(&bytes[..4], b"QMDL");
            assert_eq!(
                u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
                u32::from(dense)
            );
            let restored = read_model(&path).unwrap();
            assert_eq!(restored.graph.h, original.graph.h);
            assert_eq!(restored.graph.j, original.graph.j);
            assert_eq!(restored.graph.edges, original.graph.edges);
            assert_eq!(restored.offset.to_bits(), original.offset.to_bits());
        }
    }

    #[test]
    fn model_file_rejects_truncation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("truncated.qmodel");
        for dense in [false, true] {
            write_model(&path, &model(dense)).unwrap();
            let full = std::fs::metadata(&path).unwrap().len();
            let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            for end in (0..full).rev() {
                file.set_len(end).unwrap();
                let err = read_model(&path).unwrap_err().to_string();
                assert!(err.contains(path.to_str().unwrap()), "{err}");
            }
        }
    }

    #[test]
    fn model_file_rejects_dense_count_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad-count.qmodel");
        write_model(&path, &model(true)).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[20..28].copy_from_slice(&2_u64.to_le_bytes());
        std::fs::write(&path, bytes).unwrap();
        assert!(read_model(&path).unwrap_err().to_string().contains("dense"));
    }

    fn coeff() -> impl Strategy<Value = f64> {
        (-16i16..=16).prop_map(|value| f64::from(value) / 8.0)
    }

    fn upper_pairs(nodes: usize) -> Vec<(usize, usize)> {
        (0..nodes)
            .flat_map(|u| (u + 1..nodes).map(move |v| (u, v)))
            .collect()
    }

    fn model_from_parts(
        pairs: Vec<(usize, usize)>,
        keep: Vec<bool>,
        h: Vec<f64>,
        couplings: Vec<f64>,
        offset: f64,
        dense: bool,
    ) -> RealModel {
        let (edges, j) = if dense {
            (pairs, couplings)
        } else {
            pairs
                .into_iter()
                .zip(couplings)
                .zip(keep)
                .filter_map(|((edge, coupling), kept)| kept.then_some((edge, coupling)))
                .unzip()
        };
        RealModel {
            graph: IsingGraph::new(h, j, edges),
            offset,
        }
    }

    fn valid_model(dense: bool) -> impl Strategy<Value = RealModel> {
        (0usize..=5).prop_flat_map(move |nodes| {
            let pairs = upper_pairs(nodes);
            let count = pairs.len();
            (
                Just(pairs),
                proptest::collection::vec(any::<bool>(), count),
                proptest::collection::vec(coeff(), nodes),
                proptest::collection::vec(coeff(), count),
                coeff(),
                Just(dense),
            )
                .prop_map(|(pairs, keep, h, couplings, offset, dense)| {
                    model_from_parts(pairs, keep, h, couplings, offset, dense)
                })
        })
    }

    fn persist_off() -> ProptestConfig {
        ProptestConfig {
            failure_persistence: Some(Box::new(FileFailurePersistence::Off)),
            ..ProptestConfig::default()
        }
    }

    proptest! {
        #![proptest_config(persist_off())]

        #[test]
        fn generated_models_round_trip(original in prop_oneof![valid_model(false), valid_model(true)]) {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("generated.qmodel");
            write_model(&path, &original).unwrap();
            let restored = read_model(&path).unwrap();
            prop_assert_eq!(restored.graph.h, original.graph.h);
            prop_assert_eq!(restored.graph.j, original.graph.j);
            prop_assert_eq!(restored.graph.edges, original.graph.edges);
            prop_assert_eq!(restored.offset.to_bits(), original.offset.to_bits());
        }

        #[test]
        fn generated_prefixes_are_rejected(original in valid_model(false), cut in 0u64..4096) {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("prefix.qmodel");
            write_model(&path, &original).unwrap();
            let full = std::fs::metadata(&path).unwrap().len();
            let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            file.set_len(cut % full).unwrap();
            let err = read_model(&path).unwrap_err().to_string();
            prop_assert!(err.contains(path.to_str().unwrap()));
        }

        #[test]
        fn generated_trailing_bytes_are_rejected(original in valid_model(true)) {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("trailing.qmodel");
            write_model(&path, &original).unwrap();
            let mut bytes = std::fs::read(&path).unwrap();
            bytes.push(0);
            std::fs::write(&path, bytes).unwrap();
            let err = read_model(&path).unwrap_err().to_string();
            prop_assert!(err.contains("trailing"));
        }

        #[test]
        fn generated_dense_counts_are_rejected(original in valid_model(true)) {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("dense-count.qmodel");
            write_model(&path, &original).unwrap();
            let mut bytes = std::fs::read(&path).unwrap();
            let couplers = u64::from_le_bytes(bytes[20..28].try_into().unwrap());
            bytes[20..28].copy_from_slice(&couplers.wrapping_add(1).to_le_bytes());
            std::fs::write(&path, bytes).unwrap();
            let err = read_model(&path).unwrap_err().to_string();
            prop_assert!(err.contains("dense"));
        }
    }
}
