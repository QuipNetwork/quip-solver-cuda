//! Counted little-endian metadata sections.
//!
//! The framing matches the family readers: a `u16` section count, then
//! records of `u16` kind, `u32` byte length, and payload. The first matching
//! kind wins. A short or inconsistent buffer returns [`None`].

/// Payload of the first section whose kind equals `kind`.
#[must_use]
pub(crate) fn section(metadata: &[u8], kind: u16) -> Option<&[u8]> {
    let (count, mut rest) = metadata.split_first_chunk::<2>()?;
    for _ in 0..u16::from_le_bytes(*count) {
        let (head, tail) = rest.split_first_chunk::<6>()?;
        let len = usize::try_from(u32::from_le_bytes([head[2], head[3], head[4], head[5]])).ok()?;
        let (payload, next) = tail.split_at_checked(len)?;
        if u16::from_le_bytes([head[0], head[1]]) == kind {
            return Some(payload);
        }
        rest = next;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::section;

    fn frame(sections: &[(u16, &[u8])]) -> Vec<u8> {
        let mut buf = u16::try_from(sections.len())
            .unwrap()
            .to_le_bytes()
            .to_vec();
        for &(kind, payload) in sections {
            buf.extend_from_slice(&kind.to_le_bytes());
            let len = u32::try_from(payload.len()).unwrap();
            buf.extend_from_slice(&len.to_le_bytes());
            buf.extend_from_slice(payload);
        }
        buf
    }

    #[test]
    fn returns_the_first_matching_payload() {
        let buf = frame(&[(1, b"one"), (2, b"two"), (1, b"again")]);
        assert_eq!(section(&buf, 1), Some(&b"one"[..]));
        assert_eq!(section(&buf, 2), Some(&b"two"[..]));
        assert_eq!(section(&buf, 9), None);
    }

    #[test]
    fn reads_kind_and_length_as_little_endian() {
        // One section, kind 0x0201, length 4, payload "abcd".
        let buf = [
            0x01, 0x00, 0x01, 0x02, 0x04, 0x00, 0x00, 0x00, b'a', b'b', b'c', b'd',
        ];
        assert_eq!(section(&buf, 0x0201), Some(&b"abcd"[..]));
        assert_eq!(section(&buf, 0x0102), None);
    }

    #[test]
    fn empty_zero_and_truncated_inputs_are_absent() {
        assert_eq!(section(&[], 1), None);
        assert_eq!(section(&[0x00], 1), None);
        assert_eq!(section(&0u16.to_le_bytes(), 1), None);
        let mut short_head = 1u16.to_le_bytes().to_vec();
        short_head.extend_from_slice(&[1, 0, 4]);
        assert_eq!(section(&short_head, 1), None);
        let mut short_payload = frame(&[(7, b"abcd")]);
        short_payload.pop();
        assert_eq!(section(&short_payload, 7), None);
    }

    #[test]
    fn a_length_past_the_buffer_rejects_that_section() {
        let mut buf = 1u16.to_le_bytes().to_vec();
        buf.extend_from_slice(&5u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(b"short");
        assert_eq!(section(&buf, 5), None);
    }

    #[test]
    fn a_later_section_is_reached_only_after_a_complete_earlier_one() {
        let buf = frame(&[(3, b""), (4, b"tail")]);
        assert_eq!(section(&buf, 4), Some(&b"tail"[..]));
        let mut broken = 2u16.to_le_bytes().to_vec();
        broken.extend_from_slice(&3u16.to_le_bytes());
        broken.extend_from_slice(&4u32.to_le_bytes());
        broken.extend_from_slice(b"nope");
        assert_eq!(section(&broken, 4), None);
    }

    use proptest::prelude::*;
    use proptest::test_runner::{Config, FileFailurePersistence};

    fn proptest_config() -> Config {
        Config::with_failure_persistence(FileFailurePersistence::Off)
    }

    proptest! {
        #![proptest_config(proptest_config())]

        #[test]
        fn valid_framed_sections_return_the_first_payload(
            sections in prop::collection::vec(
                (any::<u16>(), prop::collection::vec(any::<u8>(), 0..=32)),
                0..=6,
            )
        ) {
            let pairs: Vec<(u16, &[u8])> = sections.iter().map(|(kind, payload)| (*kind, payload.as_slice())).collect();
            let buf = frame(&pairs);
            let mut seen = std::collections::BTreeSet::new();
            for (kind, payload) in &sections {
                if seen.insert(*kind) {
                    prop_assert_eq!(section(&buf, *kind), Some(payload.as_slice()));
                }
            }
        }

        #[test]
        fn a_truncated_payload_is_absent(
            kind in any::<u16>(),
            payload in prop::collection::vec(any::<u8>(), 1..=32),
        ) {
            let buf = frame(&[(kind, payload.as_slice())]);
            let short = &buf[..buf.len() - 1];
            prop_assert_eq!(section(short, kind), None);
        }

        #[test]
        fn the_first_matching_section_wins(
            kind in any::<u16>(),
            other in any::<u16>(),
            prefix in prop::collection::vec(any::<u8>(), 0..=16),
            first in prop::collection::vec(any::<u8>(), 0..=16),
            second in prop::collection::vec(any::<u8>(), 0..=16),
        ) {
            prop_assume!(other != kind);
            prop_assume!(first != second);
            let buf = frame(&[
                (other, prefix.as_slice()),
                (kind, first.as_slice()),
                (kind, second.as_slice()),
            ]);
            prop_assert_eq!(section(&buf, kind), Some(first.as_slice()));
            prop_assert_eq!(section(&buf, other), Some(prefix.as_slice()));
        }
    }
}
