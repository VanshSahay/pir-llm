use pir_core::field::{FieldElement, M31};
use rayon::prelude::*;

/// An in-memory shard of the embedding table.
///
/// In the basic replicated PIR model, every replica holds the full table.
/// The shard stores quantized i16 values and computes dot products mod M31.
#[derive(Debug, Clone)]
pub struct EmbeddingShard {
    /// Shape: [vocab_size, d_model]
    vocab_size: usize,
    d_model: usize,
    /// Row-major flat storage: table[token_id][dim] = data[token_id * d_model + dim]
    data: Vec<i16>,
}

impl EmbeddingShard {
    /// Create a new shard from quantized embedding data.
    pub fn new(vocab_size: usize, d_model: usize, data: Vec<i16>) -> Self {
        assert_eq!(data.len(), vocab_size * d_model);
        EmbeddingShard {
            vocab_size,
            d_model,
            data,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    /// Compute the dot product of a query vector with the embedding table.
    ///
    /// For each dimension d, computes:
    ///   answer[d] = Σ_i query[i] * fq(table[i][d])  mod M31
    ///
    /// where fq maps i16 values to F_q: non-negative values stay as-is,
    /// negative values become M31 + value (i.e., the canonical mod-M31 representation).
    ///
    /// Find the top-k most similar tokens to a query embedding by dot product.
    ///
    /// The query is an f32 embedding (already dequantized). We compute dot products
    /// against the stored i16 table rows. Returns (token_id, score) pairs sorted
    /// by descending score.
    pub fn find_neighbors(&self, embedding: &[f32], k: usize) -> Vec<(usize, f32)> {
        assert_eq!(embedding.len(), self.d_model);

        let d_model = self.d_model;

        // Compute dot product for each row in parallel
        let mut scores: Vec<(usize, f32)> = (0..self.vocab_size)
            .into_par_iter()
            .map(|token_id| {
                let row_start = token_id * d_model;
                let mut dot = 0.0f32;
                for d in 0..d_model {
                    dot += embedding[d] * self.data[row_start + d] as f32;
                }
                (token_id, dot)
            })
            .collect();

        // Sort descending by score and take top k
        scores.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scores.truncate(k);
        scores
    }

    /// Uses rayon for parallel computation across rows.
    /// Uses u128 accumulator to avoid overflow.
    pub fn dot_product_mod_p(&self, query: &[FieldElement]) -> Vec<FieldElement> {
        assert_eq!(
            query.len(),
            self.vocab_size,
            "query length {} != vocab_size {}",
            query.len(),
            self.vocab_size
        );

        let d_model = self.d_model;

        // Parallel fold: each chunk accumulates a full d_model-width accumulator.
        // We use u128 to safely hold the sum of up to vocab_size terms,
        // where each term is at most (M31-1)^2 ≈ 2^62.
        let chunks: Vec<Vec<u128>> = query
            .par_iter()
            .enumerate()
            .fold(
                || vec![0u128; d_model],
                |mut acc, (i, q)| {
                    let q_val = q.value() as u128;
                    if q_val != 0 {
                        let row_start = i * d_model;
                        for d in 0..d_model {
                            let raw = self.data[row_start + d];
                            let table_val = if raw >= 0 {
                                raw as u128
                            } else {
                                // -x ≡ M31 - |x| (mod M31)
                                (M31 as i32 + raw as i32) as u32 as u128
                            };
                            acc[d] += q_val * table_val;
                        }
                    }
                    acc
                },
            )
            .collect();

        // Sum all chunk results
        let mut total = vec![0u128; d_model];
        for chunk in &chunks {
            for d in 0..d_model {
                total[d] += chunk[d];
            }
        }

        // Reduce each dimension modulo M31
        total
            .into_par_iter()
            .map(|sum| FieldElement::from_u128(sum))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    fn make_test_shard(vocab_size: usize, d_model: usize) -> EmbeddingShard {
        use rand::RngCore;
        let mut rng = ChaCha20Rng::seed_from_u64(12345);
        let data: Vec<i16> = (0..vocab_size * d_model)
            .map(|_| ((rng.next_u32() % 65536) as i32 - 32768) as i16)
            .collect();
        EmbeddingShard::new(vocab_size, d_model, data)
    }

    #[test]
    fn test_dot_product_single_row() {
        let shard = make_test_shard(10, 4);
        // Query for token 3: e_3
        let mut query = vec![FieldElement::ZERO; 10];
        query[3] = FieldElement::ONE;

        let result = shard.dot_product_mod_p(&query);

        // Should return row 3, mapped into F_q
        for d in 0..4 {
            let raw = shard.data[3 * 4 + d];
            let expected_val = if raw >= 0 {
                raw as u32
            } else {
                (M31 as i32 + raw as i32) as u32
            };
            assert_eq!(result[d].value(), expected_val);
        }
    }

    #[test]
    fn test_dot_product_linearity() {
        let shard = make_test_shard(20, 8);

        let mut rng = ChaCha20Rng::seed_from_u64(42);
        let q1 = FieldElement::random_vector(20, &mut rng);
        let q2 = FieldElement::random_vector(20, &mut rng);

        let a1 = shard.dot_product_mod_p(&q1);
        let a2 = shard.dot_product_mod_p(&q2);

        // dot(q1+q2, T) should equal dot(q1, T) + dot(q2, T)
        let q_sum: Vec<FieldElement> = q1.iter().zip(&q2).map(|(a, b)| a.add(b)).collect();
        let a_sum = shard.dot_product_mod_p(&q_sum);

        for d in 0..8 {
            assert_eq!(a1[d].add(&a2[d]), a_sum[d]);
        }
    }
}
