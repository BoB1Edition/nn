use std::{error::Error, time::SystemTime};

use network::{link::Link, network::Network, neuron::{ActivationFunction, Neuron}};

#[derive(Debug, Clone)]
struct QA {
    v: Vec<f64>,
    a: f64,
}

#[derive(Debug)]
struct VQA {
    v: Vec<QA>,
    output: usize,
    right_a: usize,
}

impl VQA {
    pub fn new(v: Vec<QA>) -> Self {
        Self {
            v: v,
            output: 0,
            right_a: 0,
        }
    }
}

impl network::neuron::EducationNeuron for VQA {
    fn count(&self) -> usize {
        self.v.len() * 10_000_0000
    }

    fn get_question_vec(&self) -> Vec<f64> {
        self.v[self.output].v.clone()
    }

    fn get_answer(&self) -> f64 {
        self.v[self.output].a.clone()
    }

    fn next(&mut self) {
        self.output = (self.output + 1) % self.v.len();
    }

    fn is_finish(&mut self, ans: f64) -> bool {
        if (self.get_answer() - ans).abs() < 0.001 {
            self.right_a += 1;
        } else {
            self.right_a = 0;
        }
        self.right_a == self.v.len()
    }
}

fn print_data(nn: &mut Network) -> Result<(), Box<dyn Error>> {
    let inputs = vec![0.0, 0.0];
    let ans = nn.forward(inputs.clone())?;
    println!("input: {inputs:+?}, ans: {ans:+?}");

    let inputs = vec![0.0, 1.0];
    let ans = nn.forward(inputs.clone())?;
    println!("input: {inputs:+?}, ans: {ans:+?}");

    let inputs = vec![1.0, 0.0];
    let ans = nn.forward(inputs.clone())?;
    println!("input: {inputs:+?}, ans: {ans:+?}");

    let inputs = vec![1.0, 1.0];
    let ans = nn.forward(inputs.clone())?;
    println!("input: {inputs:+?}, ans: {ans:+?}");
    let now = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)?
        .as_secs();
    let filename = format!("json_{now}.json");
    nn.save(&filename)?;
    Ok(())
}

fn test_network() -> Result<(), Box<dyn Error>> {
        let links = vec![
        Link::new(4, vec![2, 3]),
        Link::new(3, vec![0, 1]),
        Link::new(2, vec![0, 1]),
    ];
    let mut nn = Network::new(links, vec![5]);

    println!("--------------------------------------------");
    println!("start data:");
    print_data(&mut nn)?;
    println!("--------------------------------------------");

    for i in 0..=20_000_000 {
        let inputs = vec![0.0, 0.0];
        let ans = nn.forward(inputs.clone())?;
        //println!("input: {inputs:+?}, ans: {ans:+?}");
        nn.backward(vec![0.0 - ans[0]])?;

        let inputs = vec![0.0, 1.0];
        let ans = nn.forward(inputs.clone())?;
        //println!("input: {inputs:+?}, ans: {ans:+?}");
        nn.backward(vec![1.0 - ans[0]])?;

        let inputs = vec![1.0, 0.0];
        let ans = nn.forward(inputs.clone())?;
        //println!("input: {inputs:+?}, ans: {ans:+?}");
        nn.backward(vec![1.0 - ans[0]])?;

        let inputs = vec![1.0, 1.0];
        let ans = nn.forward(inputs.clone())?;
        //println!("input: {inputs:+?}, ans: {ans:+?}");
        nn.backward(vec![0.0 - ans[0]])?;
        if i % 10_000 == 0 {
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
    let v_and = vec![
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
    let vqa = VQA::new(v_and.clone());
    let mut neuron = Neuron::new(2, Some(ActivationFunction::SigmoidFunction));

    neuron.education(vqa)?;

    for qa in &v_and {
        let v_q = qa.v.clone();
        let a = neuron.forward(v_q)?;
        println!("---------------------------");
        println!("q: {:?}, ra: {}, a: {}", qa.v, qa.a, a);
        println!("---------------------------");
    }
    neuron.save("neuron.json")?;
    println!("load");
    let mut neuron = Neuron::load("neuron.json")?;

    //for i in 0..1000 {
    for qa in &v_and {
        let v_q = qa.v.clone();
        let a = neuron.forward(v_q)?;
        if qa.a != a {
            println!("----------ERROR------------");
            println!("q: {:?}, ra: {}, a: {}", qa.v, qa.a, a);
            println!("----------ERROR------------");
        }
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn Error>> {
    test_neuron()?;
    test_network()?;
    Ok(())
}
