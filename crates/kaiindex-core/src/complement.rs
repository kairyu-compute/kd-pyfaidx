//! Fast LUT-based DNA/IUPAC complement and reverse-complement operations.
//!
//! Matches upstream `pyfaidx` complement table and invalid-character error positions.

/// 256-byte lookup table mapping valid DNA/IUPAC ASCII characters to their
/// complements, preserving case. Invalid bytes map to `0`.
const COMPLEMENT_LUT: [u8; 256] = {
    let mut table = [0u8; 256];
    let src = b"ACTGNactgnYRWSKMDVHBXyrwskmdvhbx";
    let dst = b"TGACNtgacnRYWSMKHBDVXrywsmkhbdvx";
    let mut i = 0;
    while i < src.len() {
        table[src[i] as usize] = dst[i];
        i += 1;
    }
    table
};

/// Complement error: offending byte and 0-based byte offset in the input slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComplementError {
    pub bad_byte: u8,
    pub index: usize,
}

impl ComplementError {
    pub fn message(self) -> String {
        let ch = self.bad_byte as char;
        format!(
            "Sequence contains non-DNA character '{}' at position {}\n",
            ch,
            self.index + 1
        )
    }
}

/// Complement ASCII DNA/IUPAC bytes in place.
#[inline]
pub fn complement_in_place(buf: &mut [u8]) -> Result<(), ComplementError> {
    for (idx, b) in buf.iter_mut().enumerate() {
        let mapped = COMPLEMENT_LUT[*b as usize];
        if mapped == 0 {
            return Err(ComplementError {
                bad_byte: *b,
                index: idx,
            });
        }
        *b = mapped;
    }
    Ok(())
}

/// Return a complemented copy of `input`.
#[inline]
pub fn complement_bytes(input: &[u8]) -> Result<Vec<u8>, ComplementError> {
    let mut out = vec![0u8; input.len()];
    for (idx, (&b, dst)) in input.iter().zip(out.iter_mut()).enumerate() {
        let mapped = COMPLEMENT_LUT[b as usize];
        if mapped == 0 {
            return Err(ComplementError {
                bad_byte: b,
                index: idx,
            });
        }
        *dst = mapped;
    }
    Ok(out)
}

/// Reverse-complement ASCII DNA/IUPAC bytes in place in a single pass.
///
/// Note: Matches `pyfaidx` `Sequence.__neg__` which reverses first (`[::-1]`)
/// and then complements, so if an invalid character is present, the reported
/// position is relative to the reversed string.
#[inline]
pub fn reverse_complement_in_place(buf: &mut [u8]) -> Result<(), ComplementError> {
    buf.reverse();
    complement_in_place(buf)
}

/// Return a reverse-complemented copy of `input` in a single allocation.
#[inline]
pub fn reverse_complement_bytes(input: &[u8]) -> Result<Vec<u8>, ComplementError> {
    let n = input.len();
    let mut out = vec![0u8; n];
    for i in 0..n {
        let b = input[n - 1 - i];
        let mapped = COMPLEMENT_LUT[b as usize];
        if mapped == 0 {
            return Err(ComplementError {
                bad_byte: b,
                index: i,
            });
        }
        out[i] = mapped;
    }
    Ok(out)
}

/// Reverse bytes in place.
#[inline]
pub fn reverse_in_place(buf: &mut [u8]) {
    buf.reverse();
}

/// ASCII uppercase in place.
#[inline]
pub fn uppercase_in_place(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        b.make_ascii_uppercase();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_complement_preserves_case_and_iupac() {
        let src = b"ACTGNactgnYRWSKMDVHBXyrwskmdvhbx";
        let expected = b"TGACNtgacnRYWSMKHBDVXrywsmkhbdvx";
        assert_eq!(complement_bytes(src).unwrap(), expected);
    }

    #[test]
    fn test_reverse_complement_roundtrip() {
        let src = b"AaCcGgTtNnRrYyWwSsKkMmDdVvHhBbXx";
        let rc = reverse_complement_bytes(src).unwrap();
        let rc2 = reverse_complement_bytes(&rc).unwrap();
        assert_eq!(rc2, src);
    }

    #[test]
    fn test_complement_invalid_character() {
        let err = complement_bytes(b"ACZGT").unwrap_err();
        assert_eq!(err.bad_byte, b'Z');
        assert_eq!(err.index, 2);
        assert!(err.message().contains("'Z' at position 3"));
    }
}
