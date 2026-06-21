use std::io::Write;

use std::path::PathBuf;

use mlp::parsing::{Entry, Stats};
use mlp::parsing::data::parse_data_file;

use clap::Parser as ClapParser;
use clap::ValueEnum;

#[derive(Debug, Copy, Clone, ValueEnum)]
pub enum WeightInitializationMethod {
	Random,
	Xavier,
	He,
	Zeros
}

#[derive(ClapParser, Debug)]
#[command(name = "trainer")]
#[command(about = "Trains the linear regression model on the data.csv file", long_about = None)]
struct Cli {
	#[arg(long, default_value_t = false)]
	plot_data_only: bool,
	
	#[arg(short, long, default_value_t = false)]
	plot: bool,
	
	#[arg(short, long, default_value_t = 0.1)]
	learning_rate: f64,

	#[arg(short, long, default_value_t = 1000)]
	epochs: usize,

	#[arg(short, long, default_value = None)]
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

struct PlotArgs<'a> {
	plot_data_only: bool,
	theta0: f64,
	theta1: f64,
	data_points: &'a Vec<Entry>,
}

// use plotters::prelude::*;

// fn generate_plot(args: PlotArgs) -> Result<(), Box<dyn std::error::Error>> {
// 	let root = BitMapBackend::new("plot.png", (640, 480)).into_drawing_area();
//     root.fill(&WHITE)?;

// 	let min_price = args.data_points.iter().map(|x| x.price).fold(f64::INFINITY, f64::min);
// 	let max_price = args.data_points.iter().map(|x| x.price).fold(f64::NEG_INFINITY, f64::max);

// 	let min_mileage = args.data_points.iter().map(|x| x.mileage).fold(f64::INFINITY, f64::min);
// 	let max_mileage = args.data_points.iter().map(|x| x.mileage).fold(f64::NEG_INFINITY, f64::max);
    
//     let mut chart = ChartBuilder::on(&root)
//         .caption("Mileage-price linear regression ", ("sans-serif", 50))
//         .margin(5)
//         .x_label_area_size(64)
//         .y_label_area_size(64)
//         .build_cartesian_2d(min_mileage..max_mileage, min_price..max_price)?;
    
//     chart.configure_mesh().draw()?;
    
//     chart.draw_series(PointSeries::of_element(
//         args.data_points.iter().map(|point| (point.mileage, point.price)),
// 		5,
//         &RED,
// 		&|coord, size, style| {
// 			EmptyElement::at(coord) + Cross::new((0, 0), size, style)
// 		}
//     ))?;

// 	if !args.plot_data_only {
// 		let theta0 = args.theta0;
// 		let theta1 = args.theta1;

// 		// println!("{:?}",	vec![(min_mileage, theta0 + theta1 * min_mileage),
// 		// 	(max_mileage, theta0 + theta1 * max_mileage)]);
// 		chart.draw_series(LineSeries::new(
// 			vec![(min_mileage, theta0 + theta1 * min_mileage),
// 			(max_mileage, theta0 + theta1 * max_mileage)],
// 			&GREEN,
// 		))?;
// 	}
    
//     root.present()?;
//     Ok(())
// }

fn main() -> Result<(), Box<dyn std::error::Error>> {
	let args = Cli::parse();

	let entries = parse_data_file(args.training_dataset_file)?;

	println!("{:?}", entries);

	let learning_rate = args.learning_rate;
	let epochs = args.epochs;
	let epsilon = args.epsilon;
	// println!("{:?}", entries);
	// println!("{:?}", args);

	// let (theta0, theta1) = linear_regression(&entries, learning_rate, iterations, epsilon);

	// let weights_file_content = format!("{},{}", theta0, theta1);
	// let mut file = std::fs::OpenOptions::new().create(true).write(true).open("weights")?;
	// file.write_all(weights_file_content.as_bytes())?;
	
	// let plot_data_only: bool = args.plot_data_only;
	// let plot: bool = args.plot;
		
	// if plot_data_only || plot {
	// 	generate_plot(PlotArgs {
	// 		plot_data_only,
	// 		theta0,
	// 		theta1,
	// 		data_points: &entries,
	// 	})?
	// }
    Ok(())
}
