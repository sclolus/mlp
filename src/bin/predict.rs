use std::path::PathBuf;
use mlp::parsing::data::{parse_data_file};
use mlp::parsing::Diagnosis;
use mlp::{Model, feedforward, binary_cross_entropy, categorical_cross_entropy, CostFunction};

use clap::Parser as ClapParser;
use ndarray::Array2;

#[derive(ClapParser, Debug)]
#[command(name = "predict")]
#[command(about = "Uses the trained model to predict the classifications of the validation examples in validation_data.csv file", long_about = None)]
struct Cli {
	#[arg(short, long, default_value_t = 64)]
	batch_size: usize,

	#[arg(short, long, default_value = "model.json")]
	model_file: PathBuf,

	#[arg(short, long, default_value = "validation_data.csv")]
	sample_dataset_file: PathBuf,

	#[arg(short, long, default_value = "binary-cross-entropy-loss")]
	cost_function: CostFunction,

	#[arg(short, long, default_value_t = false)]
	quiet: bool,
	
}


fn main() -> Result<(), Box<dyn std::error::Error>> {
	let args = Cli::parse();

	let sample_entries = parse_data_file(args.sample_dataset_file)?;
	let model_file = std::fs::File::open(args.model_file)?;
	let model: Model = serde_json::from_reader(model_file)?;
	let cost_function = args.cost_function;
	let cost_function_name: String = match cost_function {
		CostFunction::BinaryCrossEntropyLoss => "BCE".to_owned(),
		CostFunction::CategoricalCrossEntropyLoss => "CCE".to_owned(),
	};

	let sample_x = Array2::from(sample_entries.iter().map(|e| e.features).collect::<Vec<[f64; 30]>>()).t().to_owned();
	let sample_y = Array2::from_shape_vec(
		(sample_entries.len(), 2),
		sample_entries.iter().flat_map(|e| match e.diagnosis {
			Diagnosis::Benign    => [1.0f64, 0.0],
			Diagnosis::Malignant => [0.0f64, 1.0],
		}).collect::<Vec<f64>>(),
	)?.t().to_owned();

	let sample_output = feedforward(&model, &sample_x, None).pop().unwrap().a;
	let sample_cost = match cost_function {
		CostFunction::BinaryCrossEntropyLoss => binary_cross_entropy(&sample_output, &sample_y),
		CostFunction::CategoricalCrossEntropyLoss => categorical_cross_entropy(&sample_output, &sample_y),
	};
	let sample_n_correct = sample_entries.iter().enumerate()
		.filter(|(i, e)| {
			let col = sample_output.column(*i);
			matches!(e.diagnosis, Diagnosis::Benign) == (col[0] > col[1])
		})
		.count();
	let sample_accuracy = sample_n_correct as f64 / sample_entries.len() as f64;

	for (i, e) in sample_entries.iter().enumerate() {
		let col = sample_output.column(i);
		let predicted = if col[0] > col[1] { "Benign" } else { "Malignant" };
		let expected = match e.diagnosis {
			Diagnosis::Benign    => "Benign",
			Diagnosis::Malignant => "Malignant",
		};
		let mark = if predicted == expected { "✅" } else { "❌" };
		if !args.quiet { 
			println!("{mark}  id: {}  predicted: {predicted}  expected: {expected}", e.id);
		}
	}
	println!("{} loss {:.4}  acc {:.4}", cost_function_name, sample_cost, sample_accuracy);

	Ok(())
}
