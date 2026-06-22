
use std::path::PathBuf;

// use mlp::parsing::{Entry, Stats};
// use mlp::parsing::data::parse_data_file;

use clap::Parser as ClapParser;

#[derive(ClapParser, Debug)]
#[command(name = "predict")]
#[command(about = "Uses the trained model to predict the classifications of the validation examples in validation_data.csv file", long_about = None)]
struct Cli {
	#[arg(short, long, default_value_t = 64)]
	batch_size: usize,

	#[arg(short, long, default_value = "model.nparray")]
	model_file: PathBuf,

	#[arg(short, long, default_value = "validation_data.csv")]
	validation_dataset_file: PathBuf,
}


fn main() -> Result<(), Box<dyn std::error::Error>> {
	
    Ok(())
}
