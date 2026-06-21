use std::path::PathBuf;
use std::fs::File;
use std::io::Write;

use rand;
use rand::seq::SliceRandom;

use mlp::parsing::{Entry, Diagnosis};
use mlp::parsing::data::parse_data_file;

use clap::Parser as ClapParser;
use clap::ValueEnum;


#[derive(Debug, Copy, Clone, ValueEnum)]
pub enum NormalizationMethod {
	Standardisation,
	MinMaxScaling,
	MinMaxNegativeScaling,
	RobustScaling,
}

#[derive(ClapParser, Debug)]
#[command(name = "separate")]
#[command(about = "Builds a training dataset and validation dataset from a raw dataset", long_about = None)]
struct Cli {
	#[arg(short, long, default_value_t = 50.0)]
	training_proportion: f64,

	#[arg(short, long, default_value = "standardisation")]
	normalization_method: NormalizationMethod,

	#[arg(short, long, default_value = "data.csv")]
	raw_dataset_file: PathBuf,

	#[arg(short = 'T', long, default_value = "training_data.csv")]
	training_dataset_file: PathBuf,

	#[arg(short, long, default_value = "validation_data.csv")]
	validation_dataset_file: PathBuf,
}


fn normalize_entries(training_entries: &Vec<Entry>, validation_entries: &Vec<Entry>, normalization_method: NormalizationMethod) -> (Vec<Entry>, Vec<Entry>) {
	let n: f64 = training_entries.len() as f64;

	match normalization_method {
		NormalizationMethod::Standardisation => {
			let feature_means: [f64; 30] = training_entries.iter().fold([0.0_f64; 30], |mut acc, entry| {
				for (a, x) in acc.iter_mut().zip(entry.features) {
					*a += x
				}
				return acc
			}).map(|sum| sum / n);
			
			let feature_stddevs: [f64; 30] = training_entries.iter().fold([0.0_f64; 30], |mut acc, entry| {
				
				for ((a, x), mean) in acc.iter_mut().zip(entry.features).zip(feature_means) {
					*a += (x - mean).powi(2);
				}
				return acc
			}).map(|variance: f64| variance.sqrt());
			
			let normalized_training_entries = training_entries.iter().map(|e| Entry {
				id: e.id,
				features: std::array::from_fn(|i| { (e.features[i] - feature_means[i]) / (if feature_stddevs[i] < 1e-8 { 1.0_f64 } else  { feature_stddevs[i] }) }),
				diagnosis: e.diagnosis
			}).collect();

			let normalized_validation_entries = validation_entries.iter().map(|e| Entry {
				id: e.id,
				features: std::array::from_fn(|i| { (e.features[i] - feature_means[i]) / (if feature_stddevs[i] < 1e-8 { 1.0_f64 } else  { feature_stddevs[i] }) }),
				diagnosis: e.diagnosis
			}).collect();


			(normalized_training_entries, normalized_validation_entries)
		}
		NormalizationMethod::MinMaxScaling => {
			let feature_mins: [f64; 30] = training_entries.iter().fold([0.0_f64; 30], |mut acc, entry| {
				for (a, x) in acc.iter_mut().zip(entry.features) {
					*a = a.min(x);
				}
				return acc
			});
				
			let feature_maxs: [f64; 30] = training_entries.iter().fold([0.0_f64; 30], |mut acc, entry| {
				for (a, x) in acc.iter_mut().zip(entry.features) {
					*a = a.max(x)
				}
				return acc
			});

			let normalized_training_entries = training_entries.iter().map(|e| Entry {
				id: e.id,
				features: std::array::from_fn(|i| { (e.features[i] - feature_mins[i]) / (feature_maxs[i] - feature_mins[i])}),
				diagnosis: e.diagnosis
			}).collect();

			let normalized_validation_entries = validation_entries.iter().map(|e| Entry {
				id: e.id,
				features: std::array::from_fn(|i| { (e.features[i] - feature_mins[i]) / (feature_maxs[i] - feature_mins[i]) }),
				diagnosis: e.diagnosis
			}).collect();
			(normalized_training_entries, normalized_validation_entries)
		}
		NormalizationMethod::MinMaxNegativeScaling => {
			let feature_mins: [f64; 30] = training_entries.iter().fold([0.0_f64; 30], |mut acc, entry| {
				for (a, x) in acc.iter_mut().zip(entry.features) {
					*a = a.min(x);
				}
				return acc
			});
			
			let feature_maxs: [f64; 30] = training_entries.iter().fold([0.0_f64; 30], |mut acc, entry| {
				for (a, x) in acc.iter_mut().zip(entry.features) {
					*a = a.max(x)
				}
				return acc
			});

			let normalized_training_entries = training_entries.iter().map(|e| Entry {
				id: e.id,
				features: std::array::from_fn(|i| { 2.0 * (e.features[i] - feature_mins[i]) / (feature_maxs[i] - feature_mins[i]) - 1.0 }),
				diagnosis: e.diagnosis
			}).collect();

			let normalized_validation_entries = validation_entries.iter().map(|e| Entry {
				id: e.id,
				features: std::array::from_fn(|i| { 2.0 * (e.features[i] - feature_mins[i]) / (feature_maxs[i] - feature_mins[i]) - 1.0 }),
				diagnosis: e.diagnosis
			}).collect();
			(normalized_training_entries, normalized_validation_entries)
		}
		NormalizationMethod::RobustScaling => {
			let mut cols: [Vec<f64>; 30] = std::array::from_fn(|_| Vec::with_capacity(training_entries.len()));
			for entry in training_entries.iter() {
				for (col, value) in cols.iter_mut().zip(entry.features.iter()) {
					col.push(*value)
				}
			}
			
			let quartiles = |sorted: &[f64]| -> (f64, f64, f64) {
				if sorted.is_empty() {
					return (f64::NAN, f64::NAN, f64::NAN)
				}

				let pct = |p: f64| -> f64 {
					let n = sorted.len();
					let index = p * (n - 1) as f64;

					let low: usize = index.floor() as usize;
					let high: usize = index.ceil() as usize;

					sorted[low] + (sorted[high] - sorted[low]) * (index - low as f64)
				};
				(pct(0.25), pct(0.5), pct(0.75))
			};
			
			let stats: [(f64, f64, f64); 30] =  std::array::from_fn(|j| {
				cols[j].sort_by(f64::total_cmp);
				quartiles(&cols[j])
			});
			
			
			let normalized_training_entries = training_entries.iter().map(|e| Entry {
				id: e.id,
				features: std::array::from_fn(|i| { (e.features[i] - stats[i].1) / (stats[i].2 - stats[i].0)}),
				diagnosis: e.diagnosis
			}).collect();

			let normalized_validation_entries = validation_entries.iter().map(|e| Entry {
				id: e.id,
				features: std::array::from_fn(|i| { (e.features[i] - stats[i].1) / (stats[i].2 - stats[i].0)}),
				diagnosis: e.diagnosis
			}).collect();
			(normalized_training_entries, normalized_validation_entries)
		}
	}
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
	let args: Cli = Cli::parse();
	
	let mut training_entries: Vec<Entry> = parse_data_file(args.raw_dataset_file)?;
	training_entries.shuffle(&mut rand::rng());
	let validation_entries = training_entries.split_off((args.training_proportion / 100.0 * (training_entries.len() as f64)) as usize);
		
	let (normalized_training_entries, normalized_validation_entries) = normalize_entries(&training_entries, &validation_entries, args.normalization_method);

	let mut training = File::create(args.training_dataset_file)?;
	for entry in normalized_training_entries.iter() {
		write!(training, "{},{}", entry.id, match entry.diagnosis {
			Diagnosis::Benign => "B",
			Diagnosis::Malignant => "M",
		})?;
		
		for feature in entry.features.iter() {
			write!(training, ",{}", feature)?
		}
		writeln!(training)?;
	}

	let mut validation = File::create(args.validation_dataset_file)?;
	for entry in normalized_validation_entries.iter() {
		write!(validation, "{},{}", entry.id, match entry.diagnosis {
			Diagnosis::Benign => "B",
			Diagnosis::Malignant => "M",
		})?;
		
		for feature in entry.features.iter() {
			write!(validation, ",{}", feature)?;
		}
		writeln!(validation)?;
	}
	
    Ok(())
}
