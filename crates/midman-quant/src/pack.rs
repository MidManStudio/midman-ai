// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-quant.md, section "pack.rs"
// ============================================================================
//! Codes of 1 to 8 bits packed into bytes, least significant bit first.

/// How many bytes `count` codes of `bits` bits take.
pub fn packed_len(count: usize, bits: u32) -> usize {
    (count * bits as usize).div_ceil(8)
}

/// Packs `codes` (each below `2^bits`) into bytes: the first code is in the lowest bits of the
/// first byte, and a code that does not fit continues in the next byte.
///
/// # Panics
///
/// Panics if `bits` is not from 1 to 8 or a code does not fit in `bits` bits.
pub fn pack(codes: &[u8], bits: u32) -> Vec<u8> {
    assert!((1..=8).contains(&bits), "bits must be from 1 to 8");
    let mut out = vec![0u8; packed_len(codes.len(), bits)];
    let mut bit = 0usize;
    for &code in codes {
        assert!(u32::from(code) < (1u32 << bits), "the code {code} does not fit in {bits} bits");
        let (byte, shift) = (bit / 8, bit % 8);
        out[byte] |= code << shift;
        if shift + bits as usize > 8 {
            out[byte + 1] |= code >> (8 - shift);
        }
        bit += bits as usize;
    }
    out
}

/// Unpacks `out.len()` codes of `bits` bits from `bytes` into `out`.
///
/// # Panics
///
/// Panics if `bits` is not from 1 to 8 or `bytes` is too short.
pub fn unpack(bytes: &[u8], bits: u32, out: &mut [u8]) {
    assert!((1..=8).contains(&bits), "bits must be from 1 to 8");
    assert!(bytes.len() >= packed_len(out.len(), bits), "too few bytes for {} codes", out.len());
    let mask = ((1u32 << bits) - 1) as u8;
    let mut bit = 0usize;
    for slot in out.iter_mut() {
        let (byte, shift) = (bit / 8, bit % 8);
        let mut value = bytes[byte] >> shift;
        if shift + bits as usize > 8 {
            value |= bytes[byte + 1] << (8 - shift);
        }
        *slot = value & mask;
        bit += bits as usize;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use midman_foundation::Rng;

    #[test]
    fn the_size_is_the_bits_rounded_up_to_a_byte() {
        assert_eq!(packed_len(0, 4), 0);
        assert_eq!(packed_len(1, 1), 1);
        assert_eq!(packed_len(8, 1), 1);
        assert_eq!(packed_len(9, 1), 2);
        assert_eq!(packed_len(64, 4), 32);
        assert_eq!(packed_len(64, 3), 24);
        assert_eq!(packed_len(3, 3), 2);
        assert_eq!(packed_len(5, 8), 5);
    }

    #[test]
    fn the_layout_is_the_first_code_in_the_lowest_bits() {
        assert_eq!(pack(&[1, 2], 4), [0x21]);
        assert_eq!(pack(&[0xF, 0x0, 0xA], 4), [0x0F, 0x0A]);
        assert_eq!(pack(&[1, 0, 1, 1, 0, 0, 0, 1], 1), [0b1000_1101]);
        // Three bits: 5 = 101 and 3 = 011 fill bits 0 to 5; 6 = 110 has two bits in bits 6 and
        // 7 of the first byte and one in the second.
        assert_eq!(pack(&[5, 3, 6], 3), [0b1001_1101, 0b0000_0001]);
        assert_eq!(pack(&[200, 7], 8), [200, 7]);
    }

    #[test]
    fn every_width_and_length_round_trips() {
        let mut rng = Rng::seed_from_u64(3);
        for bits in 1..=8u32 {
            for count in [0usize, 1, 2, 7, 8, 9, 63, 64, 65, 1000] {
                let codes: Vec<u8> = (0..count).map(|_| rng.below(1 << bits) as u8).collect();
                let packed = pack(&codes, bits);
                assert_eq!(packed.len(), packed_len(count, bits));
                let mut back = vec![0u8; count];
                unpack(&packed, bits, &mut back);
                assert_eq!(back, codes, "{bits} bits, {count} codes");
            }
        }
    }

    #[test]
    fn a_code_that_does_not_fit_and_too_few_bytes_panic() {
        assert!(std::panic::catch_unwind(|| pack(&[16], 4)).is_err());
        assert!(std::panic::catch_unwind(|| pack(&[1], 0)).is_err());
        assert!(std::panic::catch_unwind(|| pack(&[1], 9)).is_err());
        assert!(std::panic::catch_unwind(|| unpack(&[0], 4, &mut [0u8; 3])).is_err());
        assert!(std::panic::catch_unwind(|| unpack(&[0, 0], 0, &mut [0u8; 1])).is_err());
        assert!(pack(&[15, 15], 4) == [0xFF]);
    }
}
