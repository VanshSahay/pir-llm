pub mod additive;

use crate::field::FieldElement;
use rand_chacha::ChaCha20Rng;

/// A PIR query set: one query vector per replica, plus optional decode key.
#[derive(Debug, Clone)]
pub struct QuerySet {
    /// One query vector per replica. Each vector has length vocab_size.
    pub queries: Vec<Vec<FieldElement>>,
    /// Hint for decoding. For the additive scheme, no key is needed.
    pub decode_key: DecodeKey,
}

#[derive(Debug, Clone)]
pub enum DecodeKey {
    /// Sum all answers (additive scheme).
    Sum,
}

/// A PIR scheme generates queries and decodes answers.
pub trait PirScheme: Send + Sync {
    /// Generate query vectors for retrieving message `theta`.
    fn generate_queries(&self, theta: usize, rng: &mut ChaCha20Rng) -> QuerySet;

    /// Decode the answers from all replicas into the retrieved message vector.
    fn decode(&self, answers: &[Vec<FieldElement>]) -> Vec<FieldElement>;

    /// Number of replicas (databases).
    fn n_replicas(&self) -> usize;

    /// Vocab size (number of messages).
    fn vocab_size(&self) -> usize;
}
