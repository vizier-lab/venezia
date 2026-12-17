//! Running a model below the public interface, to get scores for many
//! positions at once.

use std::path::Path;
use std::sync::Arc;

use varangian_core::{Backend, Graph, Limits, Plan, StepInput, WeightId, WeightStore};
use varangian_gguf::GgufFile;

use crate::Result;

pub struct Engine<'a> {
    backend: &'a dyn Backend,
    graph: Arc<Graph>,
    weights: Arc<dyn WeightStore>,
}

impl<'a> Engine<'a> {
    pub fn load(path: &Path, backend: &'a dyn Backend) -> Result<Self> {
        let mut file = GgufFile::open(path)?;
        let graph = varangian_models::describe(file.header())?.graph;
        let tensors = file.header().tensors.clone();
        let mut weights = backend.allocate_weights(&graph)?;
        for (i, w) in graph.weights().iter().enumerate() {
            let tensor = tensors.iter().find(|t| t.name == w.name).ok_or("a missing tensor")?;
            file.copy(tensor, |offset, piece| weights.write(WeightId(i), offset, piece))?;
        }
        weights.finish()?;
        Ok(Self { backend, graph: Arc::new(graph), weights: Arc::from(weights) })
    }

    /// A plan for one conversation, with the backend's own batch size.
    pub fn plan(&self, context: usize, outputs: usize) -> Result<Box<dyn Plan>> {
        let batch = self.backend.capabilities().batch.min(context);
        let limits = Limits { context, batch, outputs: outputs.min(batch) };
        let (graph, weights) = (Arc::clone(&self.graph), Arc::clone(&self.weights));
        Ok(self.backend.prepare(graph, weights, limits)?)
    }

    /// Scores after each of the last `outputs` tokens. The last `single` tokens
    /// are read one by one, as when writing a reply.
    pub fn scores(&self, tokens: &[u32], outputs: usize, single: usize) -> Result<Vec<f32>> {
        let batch = self.backend.capabilities().batch.min(tokens.len());
        let mut plan = self.plan(tokens.len(), outputs)?;
        let together = tokens.len() - single;
        let mut result = Vec::with_capacity(outputs * self.graph.score_count());
        let mut position = 0;
        while position < tokens.len() {
            let n = if position < together { batch.min(together - position) } else { 1 };
            let part = &tokens[position..position + n];
            position += n;
            let wanted = (position + outputs).saturating_sub(tokens.len()).min(n);
            plan.run(&StepInput { tokens: part, position: position - n, outputs: wanted })?;
            result.extend_from_slice(plan.scores());
        }
        Ok(result)
    }
}
