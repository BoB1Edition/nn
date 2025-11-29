pub mod neuron {
    use rand::Rng;
    use serde::{Deserialize, Serialize};
    use serde_json::Value;
    use std::{
        error::Error,
        f64::consts::E,
        fmt::{self},
        fs::File,
        io::Write,
        path::Path,
    };

    pub trait EducationNeuron {
        fn count(&self) -> usize;
        fn next(&mut self);
        fn get_question_vec(&self) -> Vec<f64>;

        fn get_answer(&self) -> f64;
        fn is_finish(&mut self, ans: f64) -> bool;
    }

    #[derive(Debug, Deserialize, Serialize, Clone)]
    pub enum ActivationFunction {
        IdentityFunction,
        HeavisideStepFunction,
        SigmoidFunction,
        HyperbolicFunctions,
        RectifiedLinearUnit,
        SinusoidFunctions,
    }

    #[derive(Debug, Deserialize, Serialize, Clone, PartialEq)]
    pub enum TypeNeuron {
        Input,
        Hidden,
        Output,
    }

    impl fmt::Display for ActivationFunction {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            let text = match self {
                ActivationFunction::IdentityFunction => "IdentityFunction",
                ActivationFunction::HeavisideStepFunction => "HeavisideStepFunction",
                ActivationFunction::SigmoidFunction => "SigmoidFunction",
                ActivationFunction::HyperbolicFunctions => "HyperbolicFunctions",
                ActivationFunction::RectifiedLinearUnit => "RectifiedLinearUnit",
                ActivationFunction::SinusoidFunctions => "SinusoidFunctions",
            };
            write!(f, "{}", text)
        }
    }

    #[derive(Debug, Deserialize, Serialize, Clone)]
    pub struct Neuron {
        count_call: u64,
        id: String,
        inputs: Vec<f64>,
        weight: Vec<f64>,
        count: usize,
        activation_function: ActivationFunction,
        output: f64,
        learning_rate: f64,
        neurontype: TypeNeuron,
    }

    impl Neuron {
        pub fn load<P>(path: P) -> Result<Self, Box<dyn Error>>
        where
            P: AsRef<Path>,
        {
            let file = File::open(path)?;
            let data_from_file: Value = serde_json::from_reader(file)?;
            let weight = data_from_file["weight"].as_array().ok_or("missing 'weight' array in neuron JSON")?;
            let id = data_from_file["id"].as_str().unwrap().to_string();
            let activation_function = &data_from_file["activation_function"];
            let neuron_type = match data_from_file["neuron_type"]
                .as_str()
                .unwrap_or("input")
                .to_lowercase()
                .as_str()
            {
                "hidden" => TypeNeuron::Hidden,
                "input" => TypeNeuron::Input,
                "output" => TypeNeuron::Output,
                _ => TypeNeuron::Input,
            };
            let activation_function = match activation_function
                .as_str()
                .unwrap_or("IdentityFunction")
                .to_lowercase()
                .as_str()
            {
                "identityfunction" => ActivationFunction::IdentityFunction,
                "heavisidestepfunction" => ActivationFunction::HeavisideStepFunction,
                "sigmoidfunction" => ActivationFunction::SigmoidFunction,
                "hyperbolicfunctions" => ActivationFunction::HyperbolicFunctions,
                "rectifiedlinearunit" => ActivationFunction::RectifiedLinearUnit,
                "sinusoidfunctions" => ActivationFunction::SinusoidFunctions,
                _ => ActivationFunction::IdentityFunction,
            };
            let weight: Vec<f64> = weight.clone().iter().map(|x| x.as_f64().unwrap()).collect();
            let result = Self {
                count_call: 0,
                learning_rate: 0.01,
                id: id,
                inputs: vec![0.0; weight.len()],
                weight: weight.clone(),
                count: weight.len() - 1,
                activation_function: activation_function,
                output: 0.0,
                neurontype: neuron_type,
            };
            Ok(result)
        }
        pub fn get_id(&self) -> &String {
            &self.id
        }
        pub fn set_input(&mut self, mut inputs: Vec<f64>) -> Result<(), Box<dyn Error>> {
            if self.neurontype == TypeNeuron::Input {
                return Ok(());
            }
            inputs.insert(0, 1.0);
            if inputs.len() != self.count + 1 {
                return Err(
                    "количество введённых данных не соответствует количеству нейронов".into(),
                );
            }
            self.inputs = inputs;
            Ok(())
        }
        pub fn new(
            count: usize,
            activationfunction: Option<ActivationFunction>,
            neurontype: Option<TypeNeuron>,
        ) -> Self {
            let mut rng = rand::rng();
            let af = if let Some(activationfunction) = activationfunction {
                activationfunction
            } else {
                ActivationFunction::IdentityFunction
            };
            let mut neuron = Self {
                count_call: 0,
                id: uuid::Uuid::new_v4().to_string(),
                inputs: Vec::with_capacity(count + 1),
                weight: Vec::with_capacity(count + 1),
                count: count,
                activation_function: af,
                output: 0.0,
                learning_rate: 0.1,
                neurontype: neurontype.unwrap_or(TypeNeuron::Input),
            };
            for _ in 0..count + 1 {
                neuron.weight.push(rng.random());
                neuron.inputs.push(0.0);
            }
            neuron
        }
        pub fn set_type(&mut self, neuron_type: TypeNeuron) {
            self.neurontype = neuron_type;
        }
        pub fn forward(&mut self, mut inputs: Vec<f64>) -> Result<f64, Box<dyn Error>> {
            if self.neurontype == TypeNeuron::Input {
                return Ok(inputs[0]);
            }
            inputs.insert(0, 1.0);
            if inputs.len() != self.count + 1 {
                return Err(
                    "количество введённых данных не соответствует количеству нейронов".into(),
                );
            }
            let mut sum = 0f64;
            for i in 0..inputs.len() {
                self.inputs[i] = inputs[i];
                sum += inputs[i] * self.weight[i];
            }

            let result = match self.activation_function {
                ActivationFunction::HeavisideStepFunction => Self::heaviside_step_function(sum),
                ActivationFunction::IdentityFunction => Self::identity_function(sum),
                ActivationFunction::SigmoidFunction => Self::sigmoid_function(sum),
                ActivationFunction::HyperbolicFunctions => todo!("HyperbolicFunctions"),
                ActivationFunction::RectifiedLinearUnit => todo!("RectifiedLinearUnit"),
                ActivationFunction::SinusoidFunctions => todo!("SinusoidFunctions"),
            };
            self.output = result.clone();
            Ok(result)
        }
        fn heaviside_step_function(sum: f64) -> f64 {
            if sum > 0.0 { 1.0 } else { 0.0 }
        }
        fn identity_function(sum: f64) -> f64 {
            sum
        }
        fn sigmoid_function(sum: f64) -> f64 {
            1.0 / (1.0 + E.powf(-sum))
        }

        fn derivative_function(&self, x: f64) -> f64 {
            match self.activation_function {
                ActivationFunction::HeavisideStepFunction => 1.0,
                ActivationFunction::IdentityFunction => 1.0,
                ActivationFunction::SigmoidFunction => x * (1.0 - x),
                ActivationFunction::HyperbolicFunctions => 1.0 - x * x,
                ActivationFunction::RectifiedLinearUnit => {
                    if x < 0.0 {
                        0.0
                    } else {
                        1.0
                    }
                }
                ActivationFunction::SinusoidFunctions => x.cos(),
            }
        }

        /*fn sum(&self) -> f64 {
            let mut sum = 0.0;
            for i in 0..self.inputs.len() {
                sum += self.inputs[i] * self.weight[i];
            }
            sum
        }*/

        pub fn back_propagation(&mut self, output_error: f64) -> Vec<f64> {
            if self.neurontype == TypeNeuron::Input {
                return vec![0.0; self.count]; 
            }
            self.count_call += 1;
            let derivative = self.derivative_function(self.output); // dA/dz
            let delta = output_error * derivative; // dLoss/dz

            for i in 0..self.weight.len() {
                let grad = delta * self.inputs[i];
                self.weight[i] += self.learning_rate * grad;
            }

            let mut input_errors = Vec::with_capacity(self.weight.len() - 1);
            for i in 1..self.weight.len() {
                // пропускаем bias (i=0)
                input_errors.push(delta * self.weight[i]);
            }
            input_errors
        }

        pub fn education(
            &mut self,
            mut education: impl EducationNeuron,
        ) -> Result<(), Box<dyn std::error::Error>> {
            for i in 0..education.count() {
                let vq = education.get_question_vec();
                let ra = education.get_answer();
                let a = self.forward(vq)?;
                if education.is_finish(a) {
                    println!("FINISH: {i}");
                    return Ok(());
                }
                self.back_propagation(ra - a);
                education.next();
            }
            println!("NOT FINISH");
            Ok(())
            //let count = education.count();
        }

        pub fn save(&self, filename: &str) -> Result<(), Box<dyn Error>> {
            let mut file = File::create(filename)?;
            let data = format!(
                r#"{{"id": "{}", "weight": {},  "activation_function": {}, "neuron_type": {} }}"#,
                self.id,
                serde_json::to_string(&self.weight)?,
                serde_json::to_string(&self.activation_function)?,
                serde_json::to_string(&self.neurontype)?
            );
            file.write(data.as_bytes())?;
            file.flush()?;
            Ok(())
        }
    }
}

pub mod link {
    use serde::{Deserialize, Serialize};
    #[derive(Default, Debug, Clone, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase")]
    pub struct Link {
        #[serde(rename = "id")]
        id: String,
        #[serde(rename = "connected")]
        connected: Vec<String>,
    }

    impl Link {
        pub fn new<I: ToString>(id: I, connected: Vec<I>) -> Self {
            Self {
                id: id.to_string(),
                connected: connected.iter().map(|x| x.to_string()).collect(),
            }
        }

        pub fn get_id(&self) -> String {
            return self.id.clone();
        }

        pub fn get_connected(&self) -> Vec<String> {
            return self.connected.clone();
        }
    }
}

pub mod network {
    use std::{
        collections::{HashMap, HashSet},
        error::Error,
        fs::File,
        io::Write,
        time::SystemTime,
    };

    use serde::{Deserialize, Serialize};

    use crate::{
        link::Link,
        neuron::{ActivationFunction, Neuron, TypeNeuron},
    };
    #[derive(Default, Debug, Clone, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase")]
    pub struct Network {
        #[serde(rename = "Neurons")]
        neurons: Vec<Neuron>,
        #[serde(rename = "Links")]
        links: Vec<Link>,
        out: Vec<String>,
        inputs: Vec<String>,
    }

    impl Network {
        fn check_double_neuron(&self) -> bool {
            let mut seen = HashSet::new();
            for id in &self.neurons {
                if !seen.insert(id.get_id()) {
                    return true;
                }
            }
            false
        }
        pub fn get_neuron_by_id(&mut self, id: &String) -> Result<&mut Neuron, Box<dyn Error>> {
            if self.check_double_neuron() {
                let now = SystemTime::now()
                    .duration_since(SystemTime::UNIX_EPOCH)?
                    .as_secs();
                let filename = format!("err_{now}.json");
                self.save(&filename)?;
                return Err("Neuron double".into());
            }
            let n = self.neurons.iter_mut().find(|x| id == x.get_id());
            if let Some(n) = n {
                return Ok(n);
            }
            return Err("neuron not found".into());
        }
        pub fn get_neuron_ans(
            &mut self,
            id: &String,
            neuron_map: &mut HashMap<String, f64>,
        ) -> Result<f64, Box<dyn Error>> {
            let ans = neuron_map.get(id);
            if ans.is_some() {
                return Ok(ans.unwrap().clone());
            }
            let link: Vec<&Link> = self
                .links
                .iter()
                .filter(|&link| link.get_id() == *id)
                .collect();
            if link.len() != 1 {
                return Err("link is not the only one".into());
            }
            let link = link[0].clone();
            let connected = link.get_connected();
            let mut inputs = Vec::with_capacity(connected.len());
            for id in &connected {
                let a = self.get_neuron_ans(&id, neuron_map)?;
                inputs.push(a);
            }
            let neuron = self.get_neuron_by_id(id)?;
            let ans = neuron.forward(inputs)?;
            neuron_map.insert(id.clone(), ans);
            self.get_neuron_ans(id, neuron_map)
        }
        pub fn forward(&mut self, inputs: &[f64]) -> Result<Vec<f64>, Box<dyn Error>> {
            if inputs.len() != self.inputs.len() {
                return Err("inputs not equid input neuron".into());
            }
            let mut neuron_map = HashMap::new();

            for i in 0..inputs.len() {
                let inp_id = self.inputs[i].clone();
                let neuron = self.get_neuron_by_id(&inp_id)?;
                let ans = neuron.forward(vec![inputs[i]])?;
                neuron_map.insert(neuron.get_id().to_string(), ans);
            }
            let mut result = Vec::with_capacity(self.out.len());
            let out = self.out.clone();
            for ends in &out {
                let a = self.get_neuron_ans(ends, &mut neuron_map)?;
                result.push(a);
            }
            Ok(result)
        }
        fn map_network(&self) -> HashMap<String, f64> {
            self.neurons
                .iter()
                .map(|n| (n.get_id().to_string(), 0.0))
                .collect()
        }

        fn revers(
            &mut self,
            id: &String,
            neuron_map: &mut HashMap<String, f64>,
        ) -> Result<(), Box<dyn Error>> {
            let keys: Vec<String> = neuron_map.keys().cloned().collect();
            if !keys.contains(&id) {
                return Ok(());
            }
            let links: Vec<String> = self
                .links
                .iter()
                .filter(|link| link.get_connected().contains(id))
                .map(|link| link.get_id().clone())
                .collect();
            //self.save("netowrk_1.json")?;
            if links.is_empty() {
                let n = self.get_neuron_by_id(id)?;
                let errs = n.back_propagation(neuron_map[id]);
                let l = self.get_neuron_link(id);
                errs.iter().enumerate().for_each(|(i, &v)| {
                    if let Some(x) = neuron_map.get_mut(&l[i]) {
                        *x += v;
                    }
                });
            } else {
                for link in &links {
                    if !keys.contains(&link) {
                        let n = self.get_neuron_by_id(id)?;
                        //if neuron_map.len() == 0 {
                        //self.save("maperr.json")?;
                        //}
                        let errs = n.back_propagation(neuron_map[id]);
                        let l = self.get_neuron_link(id);
                        l.iter().enumerate().for_each(|(i, v)| {
                            if let Some(x) = neuron_map.get_mut(v) {
                                *x += errs[i];
                            }
                        });
                        //println!("neuron_map: {neuron_map:+?}");
                    } else {
                        self.revers(link, neuron_map)?;
                    }
                }
            }
            neuron_map.remove(id);
            Ok(())
        }

        pub fn backward(&mut self, ans: Vec<f64>) -> Result<(), Box<dyn Error>> {
            if ans.len() != self.out.len() {
                return Err("output len not equvalent ans len".into());
            }
            let mut neuron_map: HashMap<String, f64> = self.map_network();
            for (i, output_id) in self.out.iter().enumerate() {
                if let Some(x) = neuron_map.get_mut(output_id) {
                    *x = ans[i];
                }
            }
            let keys: Vec<String> = neuron_map.keys().cloned().collect();
            //println!("neuron_map: {neuron_map:+?}");
            for id in keys {
                self.revers(&id, &mut neuron_map)?;
            }

            Ok(())
        }
        fn get_neuron_link(&self, id: &String) -> Vec<String> {
            let mut result = Vec::new();
            for link in &self.links {
                if link.get_id().eq(id) {
                    link.get_connected()
                        .iter()
                        .for_each(|x| result.push(x.clone()));
                }
            }
            return result;
        }
        pub fn save(&self, filename: &str) -> Result<(), Box<dyn Error>> {
            let mut file = File::create(filename)?;
            let data = serde_json::to_string(&self)?;
            file.write(data.as_bytes())?;
            file.flush()?;
            Ok(())
        }
        pub fn new(links: Vec<Link>, out: Vec<u64>) -> Self {
            let mut list_neuron = Vec::new();
            for l in &links {
                if !list_neuron.contains(&l.get_id()) {
                    list_neuron.push(l.get_id().to_string());
                }
                l.get_connected().iter().for_each(|x| {
                    if !list_neuron.contains(x) {
                        list_neuron.push(x.to_string());
                    }
                });
            }
            let count_neuron = list_neuron.len();
            let mut neurons = Vec::with_capacity(count_neuron);
            let mut inputs = Vec::new();
            for i in 0..count_neuron {
                let v: Vec<&Link> = links
                    .iter()
                    .filter(|x| x.get_id() == i.to_string())
                    .collect();
                let count = match v.len() {
                    0 => 1,
                    1 => v[0].get_connected().len(),
                    _ => panic!("v.len > 1: {}", v.len()),
                };
                let neuron = Neuron::new(
                    count,
                    Some(if count == 1 {
                        ActivationFunction::IdentityFunction
                    } else {
                        ActivationFunction::SigmoidFunction
                    }),
                    Some(if count == 1 {
                        TypeNeuron::Input
                    } else {
                        TypeNeuron::Hidden
                    }),
                );
                if count == 1 {
                    inputs.push(neuron.get_id().to_string());
                }
                neurons.push(neuron);
            }
            let mut resul_links = Vec::with_capacity(links.len());
            for l in links {
                let id = match l.get_id().parse::<usize>() {
                    Ok(x) => x,
                    Err(e) => {
                        println!("parce error: {}\t{}", e, l.get_id());
                        continue;
                    }
                };

                let connected: Vec<String> = l
                    .get_connected()
                    .iter()
                    .map(|id| {
                        let id = match id.parse::<usize>() {
                            Ok(x) => x,
                            Err(e) => {
                                println!("parce map error: {}\t{}", e, id);
                                return "".to_string();
                            }
                        };
                        neurons[id].get_id().to_string()
                    })
                    .collect();
                let link = Link::new(neurons[id].get_id().to_string(), connected);
                resul_links.push(link);
            }
            let out = out
                .iter()
                .map(|&x| {
                    neurons[x as usize].set_type(TypeNeuron::Output);
                    neurons[x as usize].get_id().to_string()
                })
                .collect();

            Network {
                neurons: neurons,
                links: resul_links,
                out: out,
                inputs: inputs,
            }
        }
    }
}
