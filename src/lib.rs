use serde::{Serialize, Deserialize};

pub mod parsing;

#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum ActivationFn {
	ReLu,
	Softmax,
	HyperbolicTangent,
	Logistic,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum CostFunction {
	CrossEntropyLoss,
}


#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Neuron {
	weights: Vec<f64>,
	bias: f64,
	wsum: Option<f64>,
	output: Option<f64>,
	activation_function: ActivationFn,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum LayerType {
	Input,
	Output,
	Hidden
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Layer { 
	layer_type: LayerType,
	neurons: Vec<Neuron>
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Model {
	layers: Vec<Layer>,
	cost_function: CostFunction,
}
