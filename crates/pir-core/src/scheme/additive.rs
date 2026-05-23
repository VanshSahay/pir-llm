use crate::field::FieldElement;
use crate::scheme::{DecodeKey, PirScheme, QuerySet};
use rand_chacha::ChaCha20Rng;

/// Additive N-server PIR scheme.
///
/// This is the N-server generalization of Chor et al.'s 2-server scheme.
/// It achieves rate 1/N with zero subpacketization — works immediately
/// for any vocab_size and embedding dimension.
///
/// Scheme:
/// - Generate N-1 random query vectors q_1 .. q_{N-1}
/// - Set q_N = e_θ - Σ_{j=1}^{N-1} q_j  (mod p)
/// - Each replica j returns answer_j = q_j · E  (one scalar per embedding dim)
/// - Client decodes: Σ_j answer_j = (Σ_j q_j) · E = e_θ · E = E[θ]
///
/// Privacy: each replica sees one uniform random vector, independent of θ.
pub struct AdditivePir {
    vocab_size: usize,
    n_replicas: usize,
}

impl AdditivePir {
    /// Create a new additive PIR scheme.
    ///
    /// # Panics
    /// Panics if n_replicas < 2 or vocab_size == 0.
    pub fn new(vocab_size: usize, n_replicas: usize) -> Self {
        assert!(n_replicas >= 2, "need at least 2 replicas");
        assert!(vocab_size > 0, "vocab_size must be positive");
        AdditivePir {
            vocab_size,
            n_replicas,
        }
    }
}

impl PirScheme for AdditivePir {
    fn generate_queries(&self, theta: usize, rng: &mut ChaCha20Rng) -> QuerySet {
        assert!(
            theta < self.vocab_size,
            "theta {} out of range (vocab_size={})",
            theta,
            self.vocab_size
        );

        let mut queries: Vec<Vec<FieldElement>> = (0..self.n_replicas - 1)
            .map(|_| FieldElement::random_vector(self.vocab_size, rng))
            .collect();

        // Last query = e_theta - sum of all previous queries
        let mut last = vec![FieldElement::ZERO; self.vocab_size];
        last[theta] = FieldElement::ONE;
        for q in &queries {
            for (i, elem) in q.iter().enumerate() {
                last[i] = last[i].sub(elem);
            }
        }
        queries.push(last);

        QuerySet {
            queries,
            decode_key: DecodeKey::Sum,
        }
    }

    fn decode(&self, answers: &[Vec<FieldElement>]) -> Vec<FieldElement> {
        assert!(
            answers.len() == self.n_replicas,
            "need exactly {} answer vectors, got {}",
            self.n_replicas,
            answers.len()
        );

        let d_model = answers[0].len();
        let mut result = vec![FieldElement::ZERO; d_model];

        for answer in answers {
            assert_eq!(
                answer.len(),
                d_model,
                "all answer vectors must have same length"
            );
            for (dim, elem) in answer.iter().enumerate() {
                result[dim] = result[dim].add(elem);
            }
        }

        result
    }

    fn n_replicas(&self) -> usize {
        self.n_replicas
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::M31;
    use rand::SeedableRng;

    /// Build a tiny synthetic embedding table for testing.
    fn make_embedding_table(vocab_size: usize, d_model: usize) -> Vec<Vec<i16>> {
        use rand::RngCore;
        let mut rng = ChaCha20Rng::seed_from_u64(12345);
        (0..vocab_size)
            .map(|_| {
                (0..d_model)
                    .map(|_| ((rng.next_u32() % 65536) as i32 - 32768) as i16)
                    .collect()
            })
            .collect()
    }

    /// Compute the replica answer: dot(query, embedding_table) per dimension.
    fn dot_product_mod_m31(
        query: &[FieldElement],
        table: &[Vec<i16>],
    ) -> Vec<FieldElement> {
        let d_model = table[0].len();
        let mut result = vec![FieldElement::ZERO; d_model];
        for (dim, out) in result.iter_mut().enumerate() {
            let mut sum: u128 = 0;
            for (i, q) in query.iter().enumerate() {
                sum += q.value() as u128 * (table[i][dim] as i32 as u32 as u128);
            }
            *out = FieldElement::from_u128(sum);
        }
        result
    }

    #[test]
    fn test_correctness_single_token() {
        let vocab_size = 1000;
        let d_model = 64;
        let n_replicas = 2;

        let table = make_embedding_table(vocab_size, d_model);
        let scheme = AdditivePir::new(vocab_size, n_replicas);

        let mut rng = ChaCha20Rng::seed_from_u64(999);
        let theta = 42;

        let qs = scheme.generate_queries(theta, &mut rng);
        assert_eq!(qs.queries.len(), n_replicas);
        assert!(qs.queries.iter().all(|q| q.len() == vocab_size));

        let answers: Vec<Vec<FieldElement>> = qs
            .queries
            .iter()
            .map(|q| dot_product_mod_m31(q, &table))
            .collect();

        let decoded = scheme.decode(&answers);

        // Compare decoded against the expected embedding
        let expected: Vec<FieldElement> = table[theta]
            .iter()
            .map(|&v| FieldElement::from_u64((v as i32 as u32) as u64))
            .collect();

        assert_eq!(decoded, expected);
    }

    #[test]
    fn test_correctness_all_tokens() {
        let vocab_size = 100;
        let d_model = 16;
        let n_replicas = 3;

        let table = make_embedding_table(vocab_size, d_model);
        let scheme = AdditivePir::new(vocab_size, n_replicas);

        for theta in 0..vocab_size {
            let mut rng = ChaCha20Rng::seed_from_u64(theta as u64 * 7);
            let qs = scheme.generate_queries(theta, &mut rng);
            let answers: Vec<Vec<FieldElement>> = qs
                .queries
                .iter()
                .map(|q| dot_product_mod_m31(q, &table))
                .collect();
            let decoded = scheme.decode(&answers);

            let expected: Vec<FieldElement> = table[theta]
                .iter()
                .map(|&v| FieldElement::from_u64((v as i32 as u32) as u64))
                .collect();

            assert_eq!(decoded, expected, "mismatch at theta={}", theta);
        }
    }

    #[test]
    fn test_privacy_single_replica_query_is_uniform() {
        let vocab_size = 500;
        let n_replicas = 2;
        let scheme = AdditivePir::new(vocab_size, n_replicas);

        let mut rng = ChaCha20Rng::seed_from_u64(42);
        let qs = scheme.generate_queries(7, &mut rng);

        // The first replica's query should be entirely uniform random
        let q = &qs.queries[0];
        // Check that values span a reasonable range (not all concentrated)
        let min_val = q.iter().map(|e| e.value()).min().unwrap();
        let max_val = q.iter().map(|e| e.value()).max().unwrap();
        assert!(max_val - min_val > M31 / 2, "range too narrow: {}", max_val - min_val);

        // All values in [0, M31)
        assert!(q.iter().all(|e| e.value() < M31));
    }

    #[test]
    fn test_privacy_queries_sum_to_e_theta() {
        let vocab_size = 100;
        let n_replicas = 4;
        let scheme = AdditivePir::new(vocab_size, n_replicas);
        let theta = 55;

        let mut rng = ChaCha20Rng::seed_from_u64(123);
        let qs = scheme.generate_queries(theta, &mut rng);

        // Sum all query vectors
        let mut sum = vec![FieldElement::ZERO; vocab_size];
        for q in &qs.queries {
            for (i, e) in q.iter().enumerate() {
                sum[i] = sum[i].add(e);
            }
        }

        // Should equal e_theta
        for i in 0..vocab_size {
            if i == theta {
                assert_eq!(sum[i], FieldElement::ONE);
            } else {
                assert_eq!(sum[i], FieldElement::ZERO);
            }
        }
    }

    #[test]
    fn test_n_replicas_variable() {
        for n in 2..=6 {
            let scheme = AdditivePir::new(50, n);
            assert_eq!(scheme.n_replicas(), n);

            let table = make_embedding_table(50, 8);
            let mut rng = ChaCha20Rng::seed_from_u64(42);
            let qs = scheme.generate_queries(10, &mut rng);
            let answers: Vec<Vec<FieldElement>> = qs
                .queries
                .iter()
                .map(|q| dot_product_mod_m31(q, &table))
                .collect();
            let decoded = scheme.decode(&answers);
            let expected: Vec<FieldElement> = table[10]
                .iter()
                .map(|&v| FieldElement::from_u64((v as i32 as u32) as u64))
                .collect();
            assert_eq!(decoded, expected, "failed with n_replicas={}", n);
        }
    }
}
