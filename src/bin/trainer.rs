use std::path::PathBuf;

use mlp::parsing::{Entry, Diagnosis};
use mlp::parsing::data::{parse_data_file};
use mlp::parsing::topology::{parse_topology_file};
use mlp::{Layer, Cache, Model, CostFunction, Activation, LayerType};

use clap::Parser as ClapParser;
use clap::ValueEnum;
use ndarray::{Array2, Array1, Axis};
use ndarray_rand::rand_distr::{Uniform};
use ndarray_rand::{RandomExt};
use rand::seq::SliceRandom;
	


#[derive(Debug, Copy, Clone, ValueEnum)]
pub enum WeightInitializationMethod {
	Random,
	Xavier,
	He,
	Zeros
}

#[derive(ClapParser, Debug)]
#[command(name = "trainer")]
#[command(about = "Trains the MLP model on the training_data.csv file", long_about = None)]
struct Cli {
	#[arg(long, default_value_t = false)]
	plot_data_only: bool,
	
	#[arg(short, long, default_value_t = false)]
	plot: bool,
	
	#[arg(short, long, default_value_t = 0.1)]
	learning_rate: f64,

	#[arg(long, default_value_t = 1000)]
	epochs: usize,

	#[arg(long, default_value = None)]
	epsilon: Option<f64>,

	#[arg(short, long, default_value_t = 64)]
	batch_size: usize,

	#[arg(short, long, default_value = "random")]
	weight_initialization_method: WeightInitializationMethod,

	#[arg(short, long, default_value = "model.nparray")]
	model_file: PathBuf,

	#[arg(short, long, default_value = "model.topology")]
	topology_file: PathBuf,

	#[arg(short = 'T', long, default_value = "training_data.csv")]
	training_dataset_file: PathBuf,

	#[arg(short, long, default_value = "validation_data.csv")]
	validation_dataset_file: PathBuf,
}


use plotters::prelude::*;

fn plot_metric(train: &[f64], val: &[f64], title: &str, y_label: &str, filename: &str) -> Result<(), Box<dyn std::error::Error>> {
	let root = BitMapBackend::new(filename, (800, 600)).into_drawing_area();
	root.fill(&WHITE)?;

	let all = train.iter().chain(val.iter());
	let max_y = all.clone().cloned().fold(f64::NEG_INFINITY, f64::max);
	let min_y = all.cloned().fold(f64::INFINITY, f64::min);
	let n = train.len();

	let mut chart = ChartBuilder::on(&root)
		.caption(title, ("sans-serif", 40))
		.margin(10)
		.x_label_area_size(40)
		.y_label_area_size(60)
		.build_cartesian_2d(0f64..n as f64, min_y..max_y)?;

	chart.configure_mesh()
		.x_desc("Epoch")
		.y_desc(y_label)
		.draw()?;

	chart.draw_series(LineSeries::new(
		train.iter().enumerate().map(|(i, &v)| (i as f64, v)),
		&BLUE,
	))?.label("train").legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], &BLUE));

	chart.draw_series(LineSeries::new(
		val.iter().enumerate().map(|(i, &v)| (i as f64, v)),
		&RED,
	))?.label("val").legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], &RED));

	chart.configure_series_labels().border_style(&BLACK).draw()?;

	root.present()?;
	Ok(())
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

fn binary_cross_entropy(a: &Array2<f64>, y: &Array2<f64>) -> f64 {
	let m = a.shape()[1] as f64;
	let eps = 1e-8;
	-(y * &a.mapv(|x| (x + eps).ln()) + &(1.0 - y) * &a.mapv(|x| (1.0 - x + eps).ln())).sum() / m
}

fn binary_cross_entropy_grad(a: &Array2<f64>, y: &Array2<f64>) -> Array2<f64> {
	let m = a.shape()[1] as f64;
	let eps = 1e-8;
	-(y / &a.mapv(|x| x + eps) - &((1.0 - y) / &a.mapv(|x| 1.0 - x + eps))) / m
}


fn feedforward(model: &Model, entries: &Array2<f64>, epsilon: Option<f64>) -> Vec<Cache> {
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

fn backpropagate(model: &Model, mut gradient: Array2<f64>, cache: &mut Vec<Cache>) -> Vec<(Array2<f64>, Array2<f64>)> {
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

use WeightInitializationMethod::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
	let args = Cli::parse();

	let mut entries = parse_data_file(args.training_dataset_file)?;
	let mut validation_entries = parse_data_file(args.validation_dataset_file)?;
	let topology = parse_topology_file(args.topology_file)?;

	// println!("{:?}", entries);
	// println!("{:?}", topology);
	let mut layers: Vec<Layer> = Vec::with_capacity(topology.layers.len());
	let cost_function: CostFunction = CostFunction::BinaryCrossEntropyLoss;

	for (size, activation) in topology.layers.iter() {
		let weights: Array2<f64>;
		let bias: Array2<f64>;

		let n_in: usize;
		let n_out: usize;
		
		if layers.len() == 0 { // input layer is unused
			weights = Array2::<f64>::zeros((*size, 1));
			n_out = *size;
				
		} else {
			n_in = layers[layers.len() - 1].neuron_number;
			n_out = *size;
			
			weights = match args.weight_initialization_method {
				Random => {
					let scale: f64 = 1.0;
					Array2::<f64>::random((n_out, n_in), Uniform::new(-scale, scale)?)
				}
				
				Xavier =>  {
					let limit: f64 = (6.0 / (n_in + n_out) as f64).sqrt();
					Array2::<f64>::random((n_out, n_in), Uniform::new(-limit, limit)?)
				}
				He => {
					let limit: f64 = (2.0 / (n_in) as f64).sqrt();
					Array2::<f64>::random((n_out, n_in), Uniform::new(0.0, limit)?)
				}
				Zeros => Array2::<f64>::zeros((n_out, n_in))
			};
		}
		bias = Array2::<f64>::zeros((n_out, 1));
		layers.push(Layer {
			layer_type: match layers.len() {
				0 => LayerType::Input,
				a if a == topology.layers.len() - 1 => LayerType::Output,
				_ => LayerType::Hidden,
			},
			weights,
			bias,
			neuron_number: n_out,
			activation_function: *activation,
		})
	}

	let mut model: Model = Model {
		layers,
		cost_function
	};

	// println!("{:?}", model);
	let learning_rate = args.learning_rate;
	let epochs = args.epochs;
	let epsilon = args.epsilon;
	let batch_size = args.batch_size;
	let mut rng = rand::rng();

	let mut epoch_costs: Vec<f64> = Vec::with_capacity(epochs);
	let mut epoch_accuracies: Vec<f64> = Vec::with_capacity(epochs);
	let mut val_epoch_costs: Vec<f64> = Vec::with_capacity(epochs);
	let mut val_epoch_accuracies: Vec<f64> = Vec::with_capacity(epochs);

	let val_x = Array2::from(validation_entries.iter().map(|e| e.features).collect::<Vec<[f64; 30]>>()).t().to_owned();
	let val_y = Array2::from_shape_vec(
		(validation_entries.len(), 2),
		validation_entries.iter().flat_map(|e| match e.diagnosis {
			Diagnosis::Benign    => [1.0f64, 0.0],
			Diagnosis::Malignant => [0.0f64, 1.0],
		}).collect::<Vec<f64>>(),
	)?.t().to_owned();

	for epoch in 0..epochs {
		entries.shuffle(&mut rng);

		let mut batch_cost_sum = 0.0_f64;
		let mut n_batches = 0_usize;
		let mut n_correct = 0_usize;

		for chunk in entries.chunks(batch_size) {
			let y = Array2::from_shape_vec((chunk.len(), 2), chunk.iter().flat_map(|e| match e.diagnosis {
				Diagnosis::Benign    => [1.0f64, 0.0],
				Diagnosis::Malignant => [0.0f64, 1.0],
			}).collect::<Vec<f64>>())?.t().to_owned();
			let x = Array2::from(chunk.iter().map(|e| e.features).collect::<Vec<[f64; 30]>>()).t().to_owned();

			let mut cache = feedforward(&model, &x, epsilon);
			let output = cache.last().unwrap().a.clone();
			let cost = binary_cross_entropy(&output, &y);
			let cost_gradient = binary_cross_entropy_grad(&output, &y);

			let mut gradients = backpropagate(&model, cost_gradient, &mut cache);
			for (layer, (dw, db)) in model.layers.iter_mut().filter(|l| !matches!(l.layer_type, LayerType::Input)).zip(gradients.drain(..)) {
				layer.weights.scaled_add(-learning_rate, &dw);
				layer.bias.scaled_add(-learning_rate, &db);
			}

			n_correct += chunk.iter().enumerate()
				.filter(|(i, e)| {
					let col = output.column(*i);
					matches!(e.diagnosis, Diagnosis::Benign) == (col[0] > col[1])
				})
				.count();

			batch_cost_sum += cost;
			n_batches += 1;
		}

		let epoch_cost = batch_cost_sum / n_batches as f64;
		let accuracy = n_correct as f64 / entries.len() as f64;
		epoch_costs.push(epoch_cost);
		epoch_accuracies.push(accuracy);

		let val_output = feedforward(&model, &val_x, epsilon).pop().unwrap().a;
		let val_cost = binary_cross_entropy(&val_output, &val_y);
		let val_n_correct = validation_entries.iter().enumerate()
			.filter(|(i, e)| {
				let col = val_output.column(*i);
				matches!(e.diagnosis, Diagnosis::Benign) == (col[0] > col[1])
			})
			.count();
		let val_accuracy = val_n_correct as f64 / validation_entries.len() as f64;
		val_epoch_costs.push(val_cost);
		val_epoch_accuracies.push(val_accuracy);

		println!("Epoch {}/{}: loss {:.4}  acc {:.4}  val_loss {:.4}  val_acc {:.4}",
			epoch + 1, epochs, epoch_cost, accuracy, val_cost, val_accuracy);
	}

	if args.plot {
		plot_metric(&epoch_costs, &val_epoch_costs, "Loss (CCE)", "Loss", "cost.png")?;
		plot_metric(&epoch_accuracies, &val_epoch_accuracies, "Accuracy", "Accuracy", "accuracy.png")?;
	}

	Ok(())
}
