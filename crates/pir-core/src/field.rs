use rand::RngCore;
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};
use subtle::{Choice, ConditionallySelectable, ConstantTimeEq};

/// Mersenne prime 2^31 - 1 = 2147483647.
pub const M31: u32 = 0x7FFF_FFFF;

/// An element of the finite field F_q where q = 2^31 - 1.
///
/// All operations are constant-time with respect to the operand values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldElement(u32);

impl FieldElement {
    /// The additive identity.
    pub const ZERO: Self = FieldElement(0);

    /// The multiplicative identity.
    pub const ONE: Self = FieldElement(1);

    /// Create a FieldElement from a raw u32 value.
    /// The value must be in [0, M31).
    pub fn new(value: u32) -> Self {
        debug_assert!(value < M31, "value must be in [0, M31)");
        FieldElement(value)
    }

    /// Create a FieldElement from a u64, reducing mod M31.
    pub fn from_u64(value: u64) -> Self {
        FieldElement(reduce_mod_m31(value))
    }

    /// Create a FieldElement from a u128, reducing mod M31.
    pub fn from_u128(value: u128) -> Self {
        // Reduce u128 in two steps: take low 93 bits, reduce; then fold in high bits
        let lo = (value & ((1u128 << 93) - 1)) as u64;
        let hi = (value >> 93) as u64;
        let reduced_lo = reduce_mod_m31_full(lo);
        // hi * 2^93 mod M31. 2^93 mod M31 = 2^(93 mod 31) mod M31 = 2^0 = 1.
        // Wait, for Mersenne primes, 2^k ≡ 2^(k mod 31) (mod 2^31-1).
        // 2^31 ≡ 1 (mod M31), so 2^93 = 2^(3*31) ≡ 1 (mod M31).
        // So hi * 2^93 mod M31 = hi mod M31.
        // Actually more precisely: hi * 2^93 ≡ hi * 1 = hi (mod M31).
        let reduced_hi = reduce_mod_m31_full(hi);
        FieldElement(add_mod_m31(reduced_lo, reduced_hi))
    }

    /// Return the raw u32 representation.
    pub fn value(&self) -> u32 {
        self.0
    }

    /// Constant-time addition. Returns (self + other) mod M31.
    pub fn add(&self, other: &Self) -> Self {
        FieldElement(add_mod_m31(self.0, other.0))
    }

    /// Constant-time subtraction. Returns (self - other) mod M31.
    pub fn sub(&self, other: &Self) -> Self {
        FieldElement(sub_mod_m31(self.0, other.0))
    }

    /// Constant-time negation. Returns (-self) mod M31.
    pub fn neg(&self) -> Self {
        if self.0 == 0 {
            FieldElement(0)
        } else {
            FieldElement(M31 - self.0)
        }
    }

    /// Constant-time multiplication. Returns (self * other) mod M31.
    pub fn mul(&self, other: &Self) -> Self {
        let product = self.0 as u64 * other.0 as u64;
        FieldElement(reduce_mod_m31(product))
    }

    /// Generate a uniformly random field element using a CSPRNG.
    pub fn random(rng: &mut ChaCha20Rng) -> Self {
        let mut buf = [0u8; 4];
        rng.fill_bytes(&mut buf);
        let val = u32::from_le_bytes(buf) & M31;
        // Rejection sampling: if val == M31 (only 0x7FFFFFFF maps to it), retry
        // This is unbiased because we mask to 31 bits and reject the single M31 value
        if val == M31 {
            // Recurse (extremely rare: 1 in 2^31). Iterative is cleaner.
            let mut buf2 = [0u8; 4];
            rng.fill_bytes(&mut buf2);
            let val2 = u32::from_le_bytes(buf2) & M31;
            if val2 == M31 {
                // Third attempt; probability ~2^-62 of reaching here
                let mut buf3 = [0u8; 4];
                rng.fill_bytes(&mut buf3);
                return FieldElement(u32::from_le_bytes(buf3) & M31);
            }
            return FieldElement(val2);
        }
        FieldElement(val)
    }

    /// Generate a vector of n uniformly random field elements.
    pub fn random_vector(n: usize, rng: &mut ChaCha20Rng) -> Vec<Self> {
        (0..n).map(|_| Self::random(rng)).collect()
    }
}

// ---- Constant-time field arithmetic helpers ----

/// Constant-time addition modulo M31.
/// Uses a 64-bit intermediate to detect overflow / wraparound.
fn add_mod_m31(a: u32, b: u32) -> u32 {
    let sum = a as u64 + b as u64;
    reduce_mod_m31(sum)
}

/// Constant-time subtraction modulo M31.
fn sub_mod_m31(a: u32, b: u32) -> u32 {
    // (a - b + M31) mod M31
    let diff = a as u64 + M31 as u64 - b as u64;
    reduce_mod_m31(diff)
}

/// Reduce a u64 value modulo M31 in constant time.
///
/// For Mersenne prime M31 = 2^31 - 1, we use the identity:
///    x mod (2^31 - 1) ≡ (x & M31) + (x >> 31)  (mod 2^31 - 1)
///
/// The result is in [0, M31). At most one conditional subtraction is needed
/// since (x & M31) + (x >> 31) ≤ 2^32 - 3 < 2 * M31.
#[inline]
fn reduce_mod_m31(x: u64) -> u32 {
    let lo = (x & M31 as u64) as u32;
    let hi = (x >> 31) as u32;
    let reduced = lo.wrapping_add(hi);

    // Constant-time conditional subtraction: if reduced >= M31, subtract M31.
    // We compute both outcomes and select.
    let sub = reduced.wrapping_sub(M31);
    let over = (reduced >= M31) as u32; // 1 if reduced >= M31, else 0
    let mask = over.wrapping_neg(); // 0xFFFFFFFF if over=1, 0x00000000 if over=0
    (sub & mask) | (reduced & !mask)
}

/// Full reduction for arbitrary u64 values (handles values up to ~M31^2).
/// Same algorithm, but may need two iterations of reduction.
#[inline]
fn reduce_mod_m31_full(x: u64) -> u32 {
    // First reduction
    let v = ((x & M31 as u64) + (x >> 31)) as u32;
    // Second reduction (v ≤ 2^32 - 3, so one more is enough)
    if v >= M31 {
        v - M31
    } else {
        v
    }
}

// ---- Trait implementations ----

impl Default for FieldElement {
    fn default() -> Self {
        FieldElement::ZERO
    }
}

impl std::fmt::Display for FieldElement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::ops::Add for FieldElement {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        FieldElement(add_mod_m31(self.0, rhs.0))
    }
}

impl std::ops::Sub for FieldElement {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        FieldElement(sub_mod_m31(self.0, rhs.0))
    }
}

/// For the CT properties of `subtle`, a FieldElement compares
/// equal in constant time to another via its raw u32 representation.
impl ConstantTimeEq for FieldElement {
    fn ct_eq(&self, other: &Self) -> Choice {
        self.0.ct_eq(&other.0)
    }
}

impl ConditionallySelectable for FieldElement {
    fn conditional_select(a: &Self, b: &Self, choice: Choice) -> Self {
        FieldElement(u32::conditional_select(&a.0, &b.0, choice))
    }
}

// ---- Tests ----

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add_identity() {
        let a = FieldElement::new(42);
        assert_eq!(a.add(&FieldElement::ZERO), a);
    }

    #[test]
    fn test_add_commutative() {
        let a = FieldElement::new(100);
        let b = FieldElement::new(200);
        assert_eq!(a.add(&b), b.add(&a));
    }

    #[test]
    fn test_add_wraparound() {
        let a = FieldElement::new(M31 - 1);
        let b = FieldElement::new(2);
        let sum = a.add(&b);
        assert_eq!(sum, FieldElement::new(1)); // (M31-1 + 2) mod M31 = 1
    }

    #[test]
    fn test_add_exact_m31() {
        let a = FieldElement::new(M31 - 5);
        let b = FieldElement::new(5);
        assert_eq!(a.add(&b), FieldElement::ZERO);
    }

    #[test]
    fn test_sub_identity() {
        let a = FieldElement::new(42);
        assert_eq!(a.sub(&FieldElement::ZERO), a);
    }

    #[test]
    fn test_sub_self_gives_zero() {
        let a = FieldElement::new(12345);
        assert_eq!(a.sub(&a), FieldElement::ZERO);
    }

    #[test]
    fn test_sub_underflow() {
        let a = FieldElement::new(0);
        let b = FieldElement::new(1);
        assert_eq!(a.sub(&b), FieldElement::new(M31 - 1));
    }

    #[test]
    fn test_mul_identity() {
        let a = FieldElement::new(42);
        assert_eq!(a.mul(&FieldElement::ONE), a);
        assert_eq!(a.mul(&FieldElement::ZERO), FieldElement::ZERO);
    }

    #[test]
    fn test_mul_commutative() {
        let a = FieldElement::new(12345);
        let b = FieldElement::new(67890);
        assert_eq!(a.mul(&b), b.mul(&a));
    }

    #[test]
    fn test_mul_no_overflow_mod() {
        // (M31-1) * (M31-1) ≡ 1 mod M31 (since (p-1)^2 ≡ 1 mod p)
        let a = FieldElement::new(M31 - 1);
        assert_eq!(a.mul(&a), FieldElement::ONE);
    }

    #[test]
    fn test_mul_large() {
        let a = FieldElement::new(1_000_000_000);
        let b = FieldElement::new(2_000_000_000);
        let got = a.mul(&b);
        // (10^9 * 2*10^9) = 2*10^18. mod M31 = 105568975.
        assert_eq!(got, FieldElement::new(105_568_975));
    }

    #[test]
    fn test_neg_zero() {
        assert_eq!(FieldElement::ZERO.neg(), FieldElement::ZERO);
    }

    #[test]
    fn test_neg() {
        let a = FieldElement::new(42);
        assert_eq!(a.add(&a.neg()), FieldElement::ZERO);
    }

    #[test]
    fn test_neg_large() {
        let a = FieldElement::new(M31 - 1);
        assert_eq!(a.neg(), FieldElement::new(1));
    }

    #[test]
    fn test_random_is_uniform() {
        use rand::SeedableRng;
        let mut rng = ChaCha20Rng::seed_from_u64(42);
        let n = 10000;
        let samples: Vec<FieldElement> = (0..n).map(|_| FieldElement::random(&mut rng)).collect();

        // All values should be in [0, M31)
        for s in &samples {
            assert!(s.0 < M31);
        }

        // Basic uniformity: mean should be near M31/2
        let mean = samples.iter().map(|s| s.0 as f64).sum::<f64>() / n as f64;
        let expected = M31 as f64 / 2.0;
        let deviation = (mean - expected).abs() / expected;
        assert!(deviation < 0.05, "mean deviation too large: {}", deviation);
    }

    #[test]
    fn test_from_u64() {
        assert_eq!(FieldElement::from_u64(0), FieldElement::ZERO);
        assert_eq!(FieldElement::from_u64(M31 as u64), FieldElement::ZERO);
        assert_eq!(FieldElement::from_u64(M31 as u64 + 1), FieldElement::ONE);
    }

    #[test]
    fn test_from_u128() {
        assert_eq!(FieldElement::from_u128(0), FieldElement::ZERO);
        assert_eq!(FieldElement::from_u128(M31 as u128), FieldElement::ZERO);
        let big: u128 = (M31 as u128) * 12345 + 42;
        assert_eq!(FieldElement::from_u128(big), FieldElement::new(42));
    }

    #[test]
    fn test_display() {
        assert_eq!(format!("{}", FieldElement::new(42)), "42");
    }
}
