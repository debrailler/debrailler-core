//! Braille cells: a 6-bit int, dot k (1..6) is bit k-1; Unicode is U+2800 + dots.
//!
//! ```text
//! 1 ● ● 4
//! 2 ● ● 5
//! 3 ● ● 6
//! ```

pub const BLANK: u32 = 0x2800;

pub fn to_char(dots: u8) -> char {
    char::from_u32(BLANK + u32::from(dots & 63)).expect("U+2800..U+283F are valid chars")
}

pub fn from_char(c: char) -> Option<u8> {
    let u = c as u32;
    (BLANK..BLANK + 64).contains(&u).then(|| (u - BLANK) as u8)
}

/// Seen from the other side of the sheet: columns swap (1↔4, 2↔5, 3↔6).
pub fn mirror(d: u8) -> u8 {
    ((d & 0b000111) << 3) | ((d & 0b111000) >> 3)
}

/// The cell turned by 180°: 1↔6, 2↔5, 3↔4.
pub fn rotate180(d: u8) -> u8 {
    (0..6).filter(|k| d >> k & 1 == 1).fold(0, |acc, k| acc | 1 << (5 - k))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unicode_and_symmetries() {
        assert_eq!(to_char(1), '⠁');
        assert_eq!(to_char(63), '⠿');
        assert_eq!(from_char('⠃'), Some(3));
        assert_eq!(from_char('a'), None);
        assert_eq!(mirror(1), 8); // ⠁ → ⠈
        assert_eq!(rotate180(1), 32); // ⠁ → ⠠
        assert_eq!(rotate180(0b000011), 0b110000); // dots 12 → 56
        for d in 0..64 {
            assert_eq!(mirror(mirror(d)), d);
            assert_eq!(rotate180(rotate180(d)), d);
        }
    }
}
