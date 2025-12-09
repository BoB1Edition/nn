use iced::{
    Color, Element, Program, Renderer, Theme, alignment::{Horizontal, Vertical}, widget::{column, container, mouse_area, row, text}, window
};

use iced_aw::{Menu, menu::Item};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationFunction {
    Sigmoid,
    ReLU,
    Tanh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeuronType {
    Input,
    Output,
    Hidden,
}

#[derive(Debug, Clone)]
pub struct NeuronTemplate {
    pub id: usize,
    pub activation: ActivationFunction,
    pub kind: NeuronType,
}

#[derive(Debug, Clone)]
pub struct PlacedNeuron {
    pub id: usize,
    pub x: f32, // пока не используется, но оставим
    pub y: f32,
    pub activation: ActivationFunction,
    pub kind: NeuronType,
}

#[derive(Debug, Clone)]
pub enum Message {
    // Меню
    MenuFileNew,
    MenuFileOpen,
    MenuFileSave,
    MenuFileSaveAs,
    MenuFileExit,
    MenuEditUndo,
    MenuEditRedo,
    MenuEditCut,
    MenuEditCopy,
    MenuEditPaste,
    MenuEditDelete,
    MenuViewZoomIn,
    MenuViewZoomOut,
    MenuViewNormal,
    // Выделение
    SelectNeuron(usize),
    // Заглушки для drag (позже)
    DragStart(usize),
}

pub struct NeuronEditor {
    neuron_templates: Vec<NeuronTemplate>,
    placed_neurons: Vec<PlacedNeuron>,
    selected_neuron: Option<usize>,
    next_id: usize,
    zoom: f32,
}

impl NeuronEditor {
    pub fn new() -> Self {
        let templates = vec![
            NeuronTemplate {
                id: 0,
                activation: ActivationFunction::Sigmoid,
                kind: NeuronType::Input,
            },
            NeuronTemplate {
                id: 1,
                activation: ActivationFunction::ReLU,
                kind: NeuronType::Hidden,
            },
            NeuronTemplate {
                id: 2,
                activation: ActivationFunction::Tanh,
                kind: NeuronType::Output,
            },
        ];
        Self {
            neuron_templates: templates,
            placed_neurons: Vec::new(),
            selected_neuron: None,
            next_id: 1000,
            zoom: 1.0,
        }
    }

    fn view_menu(&self) -> Element<'_, Message> {
        let file_menu = Item::with_menu(
            "File",
            vec![
                Item::new("New").event(Message::MenuFileNew),
                Item::new("Open").message(Message::MenuFileOpen),
                Item::new("Save").message(Message::MenuFileSave),
                Item::new("Save As").message(Message::MenuFileSaveAs),
                Item::Divider,
                Item::new("Exit").message(Message::MenuFileExit),
            ],
        );

        let edit_menu = Item::with_menu(
            "Edit",
            vec![
                Item::new("Undo").message(Message::MenuEditUndo),
                Item::new("Redo").message(Message::MenuEditRedo),
                Item::divider(),
                Item::new("Cut").message(Message::MenuEditCut),
                Item::new("Copy").message(Message::MenuEditCopy),
                Item::new("Paste").message(Message::MenuEditPaste),
                Item::new("Delete").message(Message::MenuEditDelete),
            ],
        );

        let view_menu = Item::with_menu(
            "View",
            vec![
                Item::new("Zoom +").message(Message::MenuViewZoomIn),
                Item::new("Zoom -").message(Message::MenuViewZoomOut),
                Item::new("Normal").message(Message::MenuViewNormal),
            ],
        );

        let menu_items = vec![file_menu, edit_menu, view_menu];

        Menu::new(menu_items).width(iced::Length::Fill).into()
    }

    fn view_palette(&self) -> Element<'_, Message> {
        let neurons: Vec<Element<_>> = self
            .neuron_templates
            .iter()
            .map(|t| {
                let label = match t.kind {
                    NeuronType::Input => "IN",
                    NeuronType::Output => "OUT",
                    NeuronType::Hidden => "HID",
                };
                let act_letter = match t.activation {
                    ActivationFunction::Sigmoid => "S",
                    ActivationFunction::ReLU => "R",
                    ActivationFunction::Tanh => "T",
                };
                let palette_style = container::Style {
                    background: Some(iced::Background::Color(Color::from_rgb(0.8, 0.8, 1.0))),
                    border: iced::border::Border {
                        radius: 10.0.into(),
                        width: 0.0,
                        color: Color::TRANSPARENT,
                    },
                    ..Default::default()
                };
                container(
                    text(format!("[{}] {}", label, act_letter))
                        .width(iced::Length::Fill)
                        .height(iced::Length::Fill),
                )
                .width(70)
                .height(40)
                .align_x(Horizontal::Center)
                .align_y(Vertical::Center)
                .style(palette_style)
                .into()
            })
            .collect();

        column(neurons).spacing(10).padding(10).into()
    }

    fn view_workspace(&self) -> Element<'_, Message> {
        let neurons: Vec<Element<_>> = self
            .placed_neurons
            .iter()
            .map(|n| {
                let base_color = match n.kind {
                    NeuronType::Input => Color::from_rgb(0.2, 0.8, 0.2),
                    NeuronType::Output => Color::from_rgb(0.8, 0.2, 0.2),
                    NeuronType::Hidden => Color::from_rgb(0.2, 0.2, 0.8),
                };
                let color = if Some(n.id) == self.selected_neuron {
                    Color::from_rgb(1.0, 0.0, 0.0) // ярко-красный при выделении
                } else {
                    base_color
                };

                // Оборачиваем в mouse_area для клика
                let palette_style = container::Style {
                    background: Some(iced::Background::Color(color)),
                    border: iced::border::Border {
                        radius: 20.0.into(),
                        width: 0.0,
                        color: Color::TRANSPARENT,
                    },
                    ..Default::default()
                };
                mouse_area(
                    container(text("●").size(24).style(color))
                        .width(40)
                        .height(40)
                        .style(palette_style),
                )
                .on_press(Message::SelectNeuron(n.id))
                .into()
            })
            .collect();

        container(row(neurons).spacing(10).padding(20))
            .width(iced::Length::Fill)
            .height(iced::Length::Fill)
            .into()
    }

    fn view_properties(&self) -> Element<'_, Message> {
        if let Some(id) = self.selected_neuron {
            if let Some(neuron) = self.placed_neurons.iter().find(|n| n.id == id) {
                let act_str = match neuron.activation {
                    ActivationFunction::Sigmoid => "Sigmoid",
                    ActivationFunction::ReLU => "ReLU",
                    ActivationFunction::Tanh => "Tanh",
                };
                let type_str = match neuron.kind {
                    NeuronType::Input => "Input",
                    NeuronType::Output => "Output",
                    NeuronType::Hidden => "Hidden",
                };
                return column![
                    text("Selected Neuron:"),
                    text(format!("ID: {}", neuron.id)),
                    text(format!("Type: {}", type_str)),
                    text(format!("Activation: {}", act_str)),
                ]
                .padding(10)
                .into();
            }
        }
        container(text("No neuron selected")).padding(10).into()
    }
}

struct State {}

struct MyRenderer {}

impl Program for NeuronEditor {
    type Executor = iced::executor::Default;
    type Message = Message;
    type Theme = Theme;
    type State = State;
    type Renderer = Renderer;
    //type Flags = ();

    /*fn new(_flags: ()) -> (Self, iced::Command<Self::Message>) {
        (Self::new(), iced::Command::none())
    }*/

    fn title(&self, _state: &Self::State, _window: iced::window::Id) -> String {
        String::from("Neuron Visual Editor")
    }

    fn update(&self, state: &mut Self::State, message: Message) -> iced::Task<Self::Message> {
        match message {
            Message::SelectNeuron(id) => {
                self.selected_neuron = Some(id);
            }
            Message::DragStart(template_id) => {
                // Заглушка: позже — перетаскивание
                if let Some(template) = self.neuron_templates.iter().find(|t| t.id == template_id) {
                    let new_id = self.next_id;
                    self.next_id += 1;
                    self.placed_neurons.push(PlacedNeuron {
                        id: new_id,
                        x: 0.0,
                        y: 0.0,
                        activation: template.activation,
                        kind: template.kind,
                    });
                }
            }
            Message::MenuFileExit => std::process::exit(0),
            _ => {}
        }
        iced::Task::none()
    }

    fn view<'a>(
        &self,
        state: &'a Self::State,
        window: iced::window::Id,
    ) -> Element<'a, Self::Message, Self::Theme, Self::Renderer> {
        let menu = self.view_menu();
        let palette = self.view_palette();
        let workspace = self.view_workspace();
        let properties = self.view_properties();

        let left_panel = column![palette, properties].spacing(20).width(220);
        let right_panel = container(workspace)
            .width(iced::Length::Fill)
            .height(iced::Length::Fill);

        let content = row![left_panel, right_panel]
            .spacing(10)
            .height(iced::Length::Fill)
            .padding(10);

        column![menu, container(content).height(iced::Length::Fill)]
            .spacing(10)
            .into()
    }
    
    fn name() -> &'static str {
        todo!()
    }
    
    fn settings(&self) -> iced::Settings {
        todo!()
    }
    
    fn window(&self) -> Option<window::Settings> {
        todo!()
    }
    
    fn boot(&self) -> (Self::State, iced::Task<Self::Message>) {
        todo!()
    }
}
