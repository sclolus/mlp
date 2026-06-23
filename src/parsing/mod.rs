
#[derive(Debug, Copy, Clone)]
pub enum Diagnosis {
	Benign,
	Malignant
}

impl TryFrom<&str> for Diagnosis  {
	type Error = Box<dyn std::error::Error>;
	fn try_from(value: &str) -> Result<Self, Box<dyn std::error::Error>> {
		match value {
			"M" => Ok(Self::Malignant),
			"B" => Ok(Self::Benign),
			_ => Err((format!("{} is not a diagnosis string", value)).into())
		}
	}
}

#[derive(Debug)]
pub struct Entry {
	pub id: usize,
	pub diagnosis: Diagnosis,
	pub features: [f64; 30],
}

#[derive(Debug, Clone, Copy)]
pub struct Stats {
	pub mean: f64,

	#[allow(dead_code)]
	pub variance: f64,
	
	pub std: f64,
}

pub mod topology {
	use std::fs;
	use pest::Parser;
	use pest_derive::Parser;
	use std::path::PathBuf;
	use crate::{Activation, Topology};


	#[derive(Parser)]
	#[grammar = "src/grammars/topology.pest"]
	struct TopologyParser;

	pub fn parse_topology_file(topology_path: PathBuf) -> Result<Topology, Box<dyn std::error::Error>> {
		let contents = fs::read_to_string(topology_path)?;

		match TopologyParser::parse(Rule::file, &contents) {
			Ok(pairs) => {
				let mut ilayer: bool = false;
				let mut olayer: bool = false;
				let mut layers: Vec<(usize, Activation)> = Vec::new();
					

				for pair in pairs {
					// println!("{:?}: {}", pair.as_rule(), pair.as_str());

					match pair.as_rule() {
						Rule::ilayer => {
							if ilayer || olayer { return Err("ilayer should start the file and only start the file".into()) }
							layers.push((30, Activation::Logistic));
							ilayer = true
						}
						Rule::olayer => {
							if !ilayer || olayer { return Err("olayer should end the file and only end the file".into()) }
							
							let mut activation_function_pair = pair.into_inner();
							let activation: Activation = match activation_function_pair.next() {
								None => Activation::Softmax,
								Some(p) => match p.as_str() {
									"relu" => Activation::ReLu,
									"sigmoid" | "logistic" => Activation::Logistic,
									"tanh" => Activation::HyperbolicTangent,
									"softmax" => Activation::Softmax,
									_ => return Err("Activation token is not an activation token, should never happen".into())
								}
							};
									
							layers.push((2, activation));
							olayer = true
						}
						Rule::hlayer => {
							if !ilayer || olayer { return Err("hlayer(s) should only be in between ilayer and olayer".into()) }
							for neuron_set in pair.into_inner() {
								let mut inner = neuron_set.into_inner();
								let n: usize = inner.next().unwrap().as_str().parse()?;
								let activation: Activation = match inner.next().unwrap().as_str() {
									"relu" => Activation::ReLu,
									"sigmoid" => Activation::Logistic,
									"logistic" => Activation::Logistic,
									"tanh" => Activation::HyperbolicTangent,
									"softmax" => Activation::Softmax,
									// "softmax" => return Err("softmax not implemented for hidden layers".into()),
									_ => return Err("Activation token is not an activation token, should never happen".into())
								};
								layers.push((n, activation))
							}
						}
						a => {
							println!("->{:?}", a)
						}
					}
				}
				Ok(Topology {
					layers
				})
			}
			Err(e) => {
				Err(format!("Failed to parse topology file: {}", e).into())
			}
		}
	}
}


pub mod data {
	use std::path::PathBuf;

	use super::{Entry, Diagnosis};
	use pest::Parser;
	use pest_derive::Parser;

	#[derive(Parser)]
	#[grammar = "./src/grammars/data.pest"]
	pub struct DataParser;

	pub fn parse_data_file(filepath: PathBuf) -> Result<Vec<Entry>, Box<dyn std::error::Error>> {
		let file_contents =
			std::fs::read_to_string(filepath).or(Err("Failed to read data.csv file"))?;
		let pairs = DataParser::parse(Rule::csv_file, &file_contents)
			.map_err(|e| format!("Failed to parse data.csv file: {}", e))?;

		let mut entries: Vec<Entry> = Vec::with_capacity(128);
		for pair in pairs.clone() {
			// println!("-{:?}: {}", pair.as_rule(), pair.as_str());
			match pair.as_rule() {
				Rule::record => {
					let mut diagnosis: Diagnosis = Diagnosis::Benign;
					let mut features = [-1.0; 30];
					let mut feature_count = 0;
					let mut id: usize = !0;

					for pair in pair.into_inner() {
						// println!("--{:?}: {}", pair.as_rule(), pair.as_str());
						match pair.as_rule() {
							Rule::id_number => {
								id = pair
									.as_str()
									.trim()
									.parse::<usize>()
									.map_err(|e| format!("Failed to parse id number: {}", e))?
							}
							Rule::diagnosis => {
								diagnosis = pair
									.as_str()
									.try_into()
									.map_err(|e| format!("Failed to parse diagnosis: {}", e))?
							}
							Rule::feature => {
								features[feature_count] = pair
									.as_str()
									.trim()
									.parse::<f64>()
									.map_err(|e| format!("Failed to parse feature #{}: {}", feature_count, e))?;
								feature_count += 1;
							}
							_ => {}
						}
					}
					entries.push(Entry { id, diagnosis, features })
				}
				_ => {}
			}
		}
		Ok(entries)
	}
}
