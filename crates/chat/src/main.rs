use std::{
    path::PathBuf,
    sync::mpsc::{self, Receiver, Sender},
    thread,
};

use chat::Chat;
use clap::Parser;
use eframe::egui;
use infer::{checkpoint, Sampler};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
#[command(about = "chat with a `train` checkpoint or gpt-2")]
struct Args {
    /// model folder: a checkpoint from `train`, or models/gpt2
    #[arg(long, default_value = "checkpoints/shakespeare")]
    model: PathBuf,
    /// the character you speak as
    #[arg(long, default_value = "YOU")]
    name: String,
    /// sampling temperature, 0 is greedy
    #[arg(long, default_value_t = 0.8)]
    temperature: f32,
}

enum Event {
    Text(String),
    /// the model is loaded, or done replying
    Ready,
    Failed(String),
}

struct Turn {
    mine: bool,
    text: String,
}

struct App {
    name: String,
    turns: Vec<Turn>,
    input: String,
    busy: bool,
    error: Option<String>,
    to_model: Sender<String>,
    from_model: Receiver<Event>,
}

fn main() -> eframe::Result {
    let args = Args::parse();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([560.0, 680.0]),
        ..Default::default()
    };
    eframe::run_native(
        "rustlm chat",
        options,
        Box::new(|cc| {
            let name = args.name.clone();
            let (to_model, from_model) = spawn_model(args, cc.egui_ctx.clone());
            Ok(Box::new(App {
                name,
                turns: Vec::new(),
                input: String::new(),
                // until the model has loaded
                busy: true,
                error: None,
                to_model,
                from_model,
            }))
        }),
    )
}

// gpt-2 takes a few seconds to load, so the worker loads it and the window opens right
// away. the worker owns the model and the chat, only text goes over the channels
fn spawn_model(args: Args, ctx: egui::Context) -> (Sender<String>, Receiver<Event>) {
    let (to_model, lines) = mpsc::channel::<String>();
    let (events, from_model) = mpsc::channel();
    thread::spawn(move || {
        // false once the window is closed
        let send = |event| {
            let ok = events.send(event).is_ok();
            ctx.request_repaint();
            ok
        };
        let (model, tokenizer) = match checkpoint::load(&args.model) {
            Ok(loaded) => loaded,
            Err(e) => {
                send(Event::Failed(e.to_string()));
                return;
            }
        };
        let sampler = Sampler {
            temperature: args.temperature,
            ..Sampler::default()
        };
        let mut chat = match Chat::new(&model, tokenizer, args.name, sampler, rand::random()) {
            Ok(chat) => chat,
            Err(e) => {
                send(Event::Failed(e.to_string()));
                return;
            }
        };
        if !send(Event::Ready) {
            return;
        }
        for line in lines {
            for text in chat.reply(&line) {
                if !send(Event::Text(text)) {
                    return;
                }
            }
            if !send(Event::Ready) {
                return;
            }
        }
    });
    (to_model, from_model)
}

impl App {
    fn send(&mut self) {
        let line = self.input.trim().to_string();
        if line.is_empty() || self.busy || self.error.is_some() {
            return;
        }
        if self.to_model.send(line.clone()).is_err() {
            self.error = Some("the model thread stopped".into());
            return;
        }
        self.input.clear();
        self.turns.push(Turn {
            mine: true,
            text: line,
        });
        self.turns.push(Turn {
            mine: false,
            text: String::new(),
        });
        self.busy = true;
    }
}

impl eframe::App for App {
    fn logic(&mut self, _ctx: &egui::Context, _frame: &mut eframe::Frame) {
        while let Ok(event) = self.from_model.try_recv() {
            match event {
                Event::Text(text) => {
                    if let Some(turn) = self.turns.last_mut() {
                        turn.text.push_str(&text);
                    }
                }
                Event::Ready => self.busy = false,
                Event::Failed(e) => {
                    self.busy = false;
                    self.error = Some(e);
                }
            }
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::bottom("input").show(ui, |ui| {
            ui.add_space(8.0);
            let hint = format!("say something as {}", self.name);
            let input = egui::TextEdit::singleline(&mut self.input)
                .hint_text(hint)
                .desired_width(f32::INFINITY);
            let response = ui.add(input);
            if response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                self.send();
                response.request_focus();
            }
            ui.add_space(8.0);
        });

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink(false)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    for turn in &self.turns {
                        // the model writes its own "NAME:" line, so yours gets one too
                        let text = if turn.mine {
                            egui::RichText::new(format!("{}:\n{}", self.name, turn.text)).strong()
                        } else {
                            egui::RichText::new(turn.text.trim_end())
                        };
                        ui.label(text.size(15.0));
                        ui.add_space(12.0);
                    }
                    if self.busy {
                        ui.spinner();
                    }
                    if let Some(e) = &self.error {
                        ui.colored_label(ui.visuals().error_fg_color, e);
                    }
                });
        });
    }
}
