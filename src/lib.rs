use serde::{Serialize, Deserialize};
use ndarray::{Array1, Array2, Axis};
use clap::ValueEnum;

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

#[derive(Serialize, Deserialize, Debug, Clone, ValueEnum)]
pub enum CostFunction {
	BinaryCrossEntropyLoss,
	CategoricalCrossEntropyLoss,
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
}


fn relu(a: Array2<f64>) -> Array2<f64> {
	a.mapv(|x| 0_f64.max(x))
}

fn tanh(a: Array2<f64>) -> Array2<f64> {
	a.mapv(|x| (x.exp() - (-x).exp()) / ((x.exp() + (-x).exp())))
}

fn logistic(a: Array2<f64>) -> Array2<f64> {
	a.mapv(|x| 1.0 / (1.0 + (-x).exp()))
}

fn softmax(a: Array2<f64>) -> Array2<f64> {
	let max = a.map_axis(Axis(0), |col| col.fold(f64::NEG_INFINITY, |a, &b| a.max(b)));
	let shifted = a - &max.insert_axis(Axis(0));
	let exp = shifted.mapv(f64::exp);
	let sum = exp.sum_axis(Axis(0)).insert_axis(Axis(0));
	exp / sum
}

fn softmax_jacobian(a: &Array1<f64>) -> Array2<f64> {
	let n = a.len();
	Array2::from_shape_fn((n, n), |(i, j)| {
		if i == j { a[i] * (1.0 - a[i]) } else { -a[i] * a[j] } 
	})
}

fn softmax_backward(a: &Array2<f64>, grad_a: &Array2<f64>) -> Array2<f64> {
	let (n, batch) = a.dim();
	let mut grad_z = Array2::<f64>::zeros((n, batch));

	for k in 0..batch {
		let da_col = grad_a.column(k);
		let a_col = a.column(k).to_owned();
		let j = softmax_jacobian(&a_col);
		let dz_col = j.t().dot(&da_col);
		grad_z.column_mut(k).assign(&dz_col);
	}
	grad_z
}


fn relu_prime(a: Array2<f64>) -> Array2<f64> {
	a.mapv(|x| if x <= 0.0 { 0.0 } else { 1.0 })
}

fn tanh_prime(a: Array2<f64>) -> Array2<f64> {
	a.mapv(|x| 1.0 - x.powi(2))
}

fn logistic_prime(a: Array2<f64>) -> Array2<f64> {
	a.mapv(|x| x * (1.0 - x))
}

pub fn categorical_cross_entropy(a: &Array2<f64>, y: &Array2<f64>) -> f64 {
	let m = a.shape()[1] as f64;
	let eps = 1e-12;
	
	-(y * &a.mapv(|x| (x + eps).ln())).sum() / m
}

pub fn categorical_cross_entropy_grad(a: &Array2<f64>, y: &Array2<f64>) -> Array2<f64> {
	let m = a.shape()[1] as f64;
	let eps = 1e-12;
	-(y / a.mapv(|x| x + eps)) / m
}

pub fn binary_cross_entropy(a: &Array2<f64>, y: &Array2<f64>) -> f64 {
	let m = a.shape()[1] as f64;
	let eps = 1e-12;
	-(y * &a.mapv(|x| (x + eps).ln()) + &(1.0 - y) * &a.mapv(|x| (1.0 - x + eps).ln())).sum() / m
}

pub fn binary_cross_entropy_grad(a: &Array2<f64>, y: &Array2<f64>) -> Array2<f64> {
	let m = a.shape()[1] as f64;
	let eps = 1e-12;
	-(y / &a.mapv(|x| x + eps) - &((1.0 - y) / &a.mapv(|x| 1.0 - x + eps))) / m
}


pub fn feedforward(model: &Model, entries: &Array2<f64>, epsilon: Option<f64>) -> Vec<Cache> {
	let mut input = entries.to_owned();
		// = Array2::from(entries.iter().map(|e| e.features).collect::<Vec<[f64; 30]>>());
	let mut cache: Vec<Cache> = Vec::with_capacity(model.layers.len());
	
	for layer in model.layers.iter().filter(|l| !matches!(l.layer_type, LayerType::Input)) {
		// println!("{:?}", layer.activation_function);

		let z: Array2<f64> = layer.weights.dot(&input) + &layer.bias;

		let activation = match layer.activation_function {
			Activation::ReLu => relu(z.clone()),
			Activation::Softmax => softmax(z.clone()),
			Activation::HyperbolicTangent => tanh(z.clone()),
			Activation::Logistic => logistic(z.clone()),
		};
		
		cache.push(Cache {
			a: activation.clone(),
			z,
			x: input.clone(),
		});

		input = activation;
	}
	cache
}

pub fn backpropagate(model: &Model, mut gradient: Array2<f64>, cache: &mut Vec<Cache>) -> Vec<(Array2<f64>, Array2<f64>)> {
	let mut gradients = Vec::with_capacity(model.layers.len());
	let non_input_layers: Vec<_> = model.layers.iter().filter(|l| !matches!(l.layer_type, LayerType::Input)).collect();
	for (layer, cache) in non_input_layers.into_iter().zip(cache.drain(..)).rev() {
		let dz = match layer.activation_function {
			Activation::ReLu => relu_prime(cache.a) * gradient,
			Activation::Softmax => softmax_backward(&cache.a, &gradient),
			Activation::HyperbolicTangent => tanh_prime(cache.a) * gradient,
			Activation::Logistic => logistic_prime(cache.a) * gradient,
		};
		let dw = dz.dot(&cache.x.t());
		let db = dz.sum_axis(Axis(1)).insert_axis(Axis(1));
		
		gradient = layer.weights.t().dot(&dz);
		gradients.push((dw, db));
	}
	gradients.reverse();
	gradients
}
