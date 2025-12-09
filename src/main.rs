#![warn(unused_variables, unused_imports)]

use std::{
    error::Error,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

use clap::{Arg, ArgMatches, Command};
use iced::Application;
use network::network::Network;
use serde_json::json;
use tokio::runtime::Runtime;
use gui;

/*#[derive(Debug, Clone)]
struct QA {
    v: Vec<f64>,
    a: f64,
}

#[derive(Debug)]
struct VQA {
    v: Vec<QA>,
    output: usize,
    right_a: Vec<f64>,
}

impl VQA {
    pub fn new(v: Vec<QA>) -> Self {
        Self {
            v: v,
            output: 0,
            right_a: Vec::new(),
        }
    }
}

impl network::neuron::EducationNeuron for VQA {
    fn count(&self) -> usize {
        self.v.len() * 1_000_000_000
    }

    fn get_question_vec(&self) -> Vec<f64> {
        self.v[self.output].v.clone()
    }

    fn get_answer(&self) -> f64 {
        self.v[self.output].a
    }

    fn next(&mut self) {
        self.output = (self.output + 1) % self.v.len();
    }

    fn is_finish(&mut self, ans: f64) -> bool {
        self.right_a.push((self.get_answer() - ans).abs());
        if self.right_a.len() > 101 {
            self.right_a.remove(0);
            let sum: f64 = self.right_a.iter().sum();
            let count = self.right_a.len() as f64;
            let average = sum/count;
            return average < 0.01;
        }
        false
    }
}

fn print_data(nn: &mut Network) -> Result<(), Box<dyn Error>> {
    let inputs = vec![0.0, 0.0];
    let ans = nn.forward(inputs.as_slice())?;
    println!("input: {inputs:+?}, ans: {ans:+?}");

    let inputs = vec![0.0, 1.0];
    let ans = nn.forward(inputs.as_slice())?;
    println!("input: {inputs:+?}, ans: {ans:+?}");

    let inputs = vec![1.0, 0.0];
    let ans = nn.forward(inputs.as_slice())?;
    println!("input: {inputs:+?}, ans: {ans:+?}");

    let inputs = vec![1.0, 1.0];
    let ans = nn.forward(inputs.as_slice())?;
    println!("input: {inputs:+?}, ans: {ans:+?}");
    /*let now = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)?
        .as_secs();
    */
    //let filename = format!("json_{now}.json");
    //nn.save(&filename)?;
    Ok(())
}

fn test_network() -> Result<(), Box<dyn Error>> {
    let links = vec![
        Link::new(4, vec![2, 3]),
        Link::new(3, vec![0, 1]),
        Link::new(2, vec![0, 1]),
    ];
    let mut nn = Network::new(links, vec![4]);

    println!("--------------------------------------------");
    println!("start data:");
    print_data(&mut nn)?;
    println!("--------------------------------------------");

    for i in 0..=20_000_000 {
        let inputs = vec![0.0, 0.0];
        let ans = nn.forward(inputs.as_slice())?;
        //println!("input: {inputs:+?}, ans: {ans:+?}");
        nn.backward(vec![0.0 - ans[0]])?;

        let inputs = vec![0.0, 1.0];
        let ans = nn.forward(inputs.as_slice())?;
        //println!("input: {inputs:+?}, ans: {ans:+?}");
        nn.backward(vec![1.0  - ans[0]])?;

        let inputs = vec![1.0, 0.0];
        let ans = nn.forward(inputs.as_slice())?;
        //println!("input: {inputs:+?}, ans: {ans:+?}");
        nn.backward(vec![1.0  - ans[0]])?;

        let inputs = vec![1.0, 1.0];
        let ans = nn.forward(inputs.as_slice())?;
        //println!("input: {inputs:+?}, ans: {ans:+?}");
        nn.backward(vec![0.0  - ans[0]])?;
        if i % 100_000 == 0 {
            println!("--------------------------------------------");
            println!("Intermediate result: {i}");
            print_data(&mut nn)?;
            println!("--------------------------------------------");
        }
        //nn.save(format!("nn_{i}.json").as_str())?;
    }
    nn.save(format!("nn.json").as_str())?;
    println!("--------------------------------------------");
    println!("end data:");
    print_data(&mut nn)?;
    println!("--------------------------------------------");
    Ok(())
}

fn test_neuron() -> Result<(), Box<dyn Error>> {
    let v_or = vec![
        QA {
            v: vec![0.0, 0.0],
            a: 0.0,
        },
        QA {
            v: vec![0.0, 1.0],
            a: 1.0,
        },
        QA {
            v: vec![1.0, 0.0],
            a: 1.0,
        },
        QA {
            v: vec![1.0, 1.0],
            a: 1.0,
        },
    ];
    let v_and = vec![
        QA {
            v: vec![0.0, 0.0],
            a: 0.0,
        },
        QA {
            v: vec![0.0, 1.0],
            a: 0.0,
        },
        QA {
            v: vec![1.0, 0.0],
            a: 0.0,
        },
        QA {
            v: vec![1.0, 1.0],
            a: 1.0,
        },
    ];
    let vqa = VQA::new(v_or.clone());
    let mut neuron = Neuron::new(2, Some(ActivationFunction::SigmoidFunction), Some(TypeNeuron::Hidden));
// тут обучаем or
    neuron.education(vqa)?;

    for qa in &v_or {
        let v_q = qa.v.clone();
        let a = neuron.forward(v_q)?;
        println!("---------------------------");
        println!("q: {:?}, ra: {}, a: {}", qa.v, qa.a, a);
        println!("---------------------------");
    }
    neuron.save("neuron_or.json")?;
    println!("load");
    let mut neuron = Neuron::load("neuron_or.json")?;

    for qa in &v_or {
        let v_q = qa.v.clone();
        let a = neuron.forward(v_q)?;
        if (qa.a - a).abs() > 0.001 {
            println!("----------ERROR------------");
            println!("q: {:?}, ra: {}, a: {}", qa.v, qa.a, a);
            println!("----------ERROR------------");
        }
    }
// тут переобучаем обученную на or модель на and, для того что бы понять возможность переобучения на новых данных
    let vqa = VQA::new(v_and.clone());
    neuron.education(vqa)?;
    neuron.save("neuron_and.json")?;
    Ok(())
}*/
fn main() -> Result<(), Box<dyn Error>> {
    let cmd = Command::new("nn")
        .bin_name("nn")
        .subcommand_required(true)
        .subcommand(
            Command::new("gui").about("Запуск GUI").arg(
                Arg::new("json")
                    .long("json")
                    .value_parser(clap::builder::PathBufValueParser::new()),
            ),
        )
        .subcommand(
            Command::new("game").about("Запуск игры").arg(
                Arg::new("json")
                    .long("json")
                    .required(true)
                    .value_parser(clap::builder::PathBufValueParser::new()),
            ),
        )
        .subcommand(
            Command::new("run")
                .about("Запуск с позицонным аргументом")
                .arg(Arg::new("path").required(true).help("Путь до файла JSON")),
        );

    let matches = cmd.get_matches();

    match matches.subcommand() {
        Some(("gui", sub_m)) => handle_gui(sub_m),
        Some(("game", sub_m)) => todo!("game"), //handle_game(sub_m),
        Some(("run", sub_m)) => handle_run(sub_m),
        _ => handle_gui(&matches),
    }
}

fn forward(
    json: serde_json::Value,
    nn: &mut Network,
) -> Result<String, Box<(dyn std::error::Error + Send + Sync + 'static)>> {
    let inputs: Vec<f64> = json
        .as_array()
        .ok_or("json not array")?
        .iter()
        .map(|x| x.as_f64().ok_or("inputs not f64"))
        .collect::<Result<Vec<_>, _>>()?;
    let result = nn.forward(inputs.as_slice()).map_err(|e| {
        let err: Box<dyn std::error::Error + Send + Sync> = Box::new(std::io::Error::new(
            std::io::ErrorKind::Other,
            e.to_string(),
        ));
        err
    })?;
    let result = json!(result);
    Ok(result.to_string().into())
}

fn backward(
    json: serde_json::Value,
    nn: &mut Network,
) -> Result<String, Box<(dyn std::error::Error + Send + Sync + 'static)>> {
    let inputs: Vec<f64> = json
        .as_array()
        .ok_or("json not array")?
        .iter()
        .map(|x| x.as_f64().ok_or("inputs not f64"))
        .collect::<Result<Vec<_>, _>>()?;
    let result = nn.backward(inputs).map_err(|e| {
        let err: Box<dyn std::error::Error + Send + Sync> = Box::new(std::io::Error::new(
            std::io::ErrorKind::Other,
            e.to_string(),
        ));
        err
    })?;
    let result = json!(result);
    Ok(result.to_string().into())
}

fn handle_run(matches: &ArgMatches) -> Result<(), Box<dyn Error>> {
    let path = matches.get_one::<String>("path").expect("Путь обязателен");
    let nn: Network = Network::load(path)?;
    let nn = Arc::new(Mutex::new(nn));

    let webport = std::env::var_os("NEURONETWORK_PORT").unwrap_or_else(|| "9898".into());
    let webport = webport.to_str().ok_or("Invalid port")?.parse::<u16>()?;

    let mut server = server::Server::new(webport);

    server.set_forward({
        let nn = Arc::clone(&nn);
        move |json| {
            let mut guard = nn.lock().map_err(|e| e.to_string())?;
            forward(json, &mut guard)
        }
    });

    server.set_save({
        let nn = Arc::clone(&nn);
        move || {
            let mut guard = nn.lock().map_err(|e| e.to_string())?;
            save(&mut guard)
        }
    });

    server.set_backward({
        let nn = Arc::clone(&nn);
        move |json| {
            let mut guard = nn.lock().map_err(|e| e.to_string())?;
            backward(json, &mut guard)
        }
    });

    // Запускаем tokio runtime в синхронной функции
    let rt = Runtime::new()?;
    rt.block_on(async { server.run().await })?;

    Ok(())
}

fn save(nn: &mut Network) -> Result<String, Box<(dyn std::error::Error + Send + Sync + 'static)>> {
    let now = SystemTime::now();
    let duration_since_epoch = now.duration_since(UNIX_EPOCH).expect("Time went backwards"); // Handle potential errors if system clock is adjusted backwards

    let timestamp_seconds = duration_since_epoch.as_secs();
    let _result = nn
        .save(format!("json_{}.json", timestamp_seconds).as_str())
        .map_err(|e| {
            let err: Box<dyn std::error::Error + Send + Sync> = Box::new(std::io::Error::new(
                std::io::ErrorKind::Other,
                e.to_string(),
            ));
            err
        })?;
    Ok("saved".into())
}

fn handle_gui(matches: &ArgMatches) -> Result<(), Box<dyn Error>> {
    use iced::Settings;
    gui::NeuronEditor::run(Settings::default())?;
    Ok(())
}
