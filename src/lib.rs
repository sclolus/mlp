use serde::{Serialize, Deserialize};
use ndarray::{Array2};

pub mod parsing;

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
pub enum Activation {
	ReLu,
	Softmax,
	HyperbolicTangent,
	Logistic,
}

#[derive(Debug, Clone)]
pub struct Topology {
	pub layers: Vec<(usize, Activation)>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum CostFunction {
	BinaryCrossEntropyLoss,
}


#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Neuron {
	weights: Array2<f64>,
	bias: Array2<f64>,
	// wsum: Option<f64>,
	// output: Option<f64>,
}

pub struct Cache {
	pub z: Array2<f64>,
	pub a: Array2<f64>,
	pub x: Array2<f64>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum LayerType {
	Input,
	Output,
	Hidden
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Layer { 
	pub layer_type: LayerType,
	// pub neurons: Vec<Neuron>,
	pub neuron_number: usize,
	pub weights: Array2<f64>,
	pub bias: Array2<f64>,
	pub activation_function: Activation,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Model {
	pub layers: Vec<Layer>,
	pub cost_function: CostFunction,
}
