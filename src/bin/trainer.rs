use std::path::PathBuf;

use mlp::parsing::{Diagnosis};
use mlp::parsing::data::{parse_data_file};
use mlp::parsing::topology::{parse_topology_file};
use mlp::{Layer, Model, CostFunction, LayerType, feedforward, backpropagate, binary_cross_entropy, binary_cross_entropy_grad, categorical_cross_entropy, categorical_cross_entropy_grad};

use clap::Parser as ClapParser;
use clap::ValueEnum;
use ndarray::{Array2};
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
	
	#[arg(short, long, default_value_t = true)]
	plot: bool,
	
	#[arg(short, long, default_value_t = 0.1)]
	learning_rate: f64,

	#[arg(long, default_value_t = 1000)]
	epochs: usize,

	#[arg(long, default_value = None)]
	patience: Option<usize>,

	#[arg(long, default_value = None)]
	epsilon: Option<f64>,

	#[arg(short, long, default_value_t = 64)]
	batch_size: usize,

	#[arg(short, long, default_value = "random")]
	weight_initialization_method: WeightInitializationMethod,

	#[arg(short, long, default_value = "model.json")]
	model_file: PathBuf,

	#[arg(short, long, default_value = "model.topology")]
	topology_file: PathBuf,

	#[arg(short = 'T', long, default_value = "training_data.csv")]
	training_dataset_file: PathBuf,

	#[arg(short, long, default_value = "validation_data.csv")]
	validation_dataset_file: PathBuf,

	#[arg(short, long, default_value = "binary-cross-entropy-loss")]
	cost_function: CostFunction,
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


use WeightInitializationMethod::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
	let args = Cli::parse();

	let mut entries = parse_data_file(args.training_dataset_file)?;
	let validation_entries = parse_data_file(args.validation_dataset_file)?;
	let topology = parse_topology_file(args.topology_file)?;

	// println!("{:?}", entries);
	// println!("{:?}", topology);
	let mut layers: Vec<Layer> = Vec::with_capacity(topology.layers.len());
	let cost_function: CostFunction = args.cost_function;
	let cost_function_name: String = match cost_function {
		CostFunction::BinaryCrossEntropyLoss => "BCE".to_owned(),
		CostFunction::CategoricalCrossEntropyLoss => "CCE".to_owned(),
	};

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

	let mut best_val_loss = f64::INFINITY;
	let mut best_model = model.clone();
	let mut patience_counter: usize = 0;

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
			let (cost, cost_gradient) = match cost_function {
				CostFunction::BinaryCrossEntropyLoss => (binary_cross_entropy(&output, &y),
														 binary_cross_entropy_grad(&output, &y)),
				CostFunction::CategoricalCrossEntropyLoss => (categorical_cross_entropy(&output, &y),
														 categorical_cross_entropy_grad(&output, &y))
			};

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
		let val_cost = match cost_function {
			CostFunction::BinaryCrossEntropyLoss => 
				binary_cross_entropy(&val_output, &val_y),
			CostFunction::CategoricalCrossEntropyLoss =>
				categorical_cross_entropy(&val_output, &val_y)
		};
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

		if let Some(patience) = args.patience {
			if val_cost < best_val_loss {
				best_val_loss = val_cost;
				best_model = model.clone();
				patience_counter = 0;
			} else {
				patience_counter += 1;
				if patience_counter >= patience {
					println!("Early stopping at epoch {}", epoch + 1);
					break;
				}
			}
		}
	}

	if args.plot {
		plot_metric(&epoch_costs, &val_epoch_costs, &format!("Loss ({})", cost_function_name), "Loss", "cost.png")?;
		plot_metric(&epoch_accuracies, &val_epoch_accuracies, "Accuracy", "Accuracy", "accuracy.png")?;
	}

	let saved_model = if args.patience.is_some() { &best_model } else { &model };
	let model_file = std::fs::File::create(args.model_file)?;
	serde_json::to_writer(model_file, saved_model)?;

	Ok(())
}
