use axum::{Json, Router, http::StatusCode, routing::{get, post}, serve};
use serde_json::Value;
use tokio::net::TcpListener;
use std::{error::Error, sync::Arc};

type HandlerFn = Arc<dyn Fn(Value) -> Result<String, Box<dyn Error + Send + Sync>> + Send + Sync>;
type HandlerGetFn = Arc<dyn Fn() -> Result<String, Box<dyn Error + Send + Sync>> + Send + Sync>;

pub struct Server {
    port: u16,
    forward_handler: Option<HandlerFn>,
    backward_handler: Option<HandlerFn>,
    save_handler: Option<HandlerGetFn>,
}

impl Server {
    pub fn new(port: u16) -> Self {
        Self {
            port,
            forward_handler: None,
            backward_handler: None,
            save_handler: None
        }
    }

    pub fn set_forward<F>(&mut self, f: F)
    where
        F: Fn(Value) -> Result<String, Box<dyn Error + Send + Sync>> + Send + Sync + 'static,
    {
        self.forward_handler = Some(Arc::new(f));
    }

    pub fn set_backward<F>(&mut self, f: F)
    where
        F: Fn(Value) -> Result<String, Box<dyn Error + Send + Sync>> + Send + Sync + 'static,
    {
        self.backward_handler = Some(Arc::new(f));
    }

    pub fn set_save<F>(&mut self, f: F)
    where
        F: Fn() -> Result<String, Box<dyn Error + Send + Sync>> + Send + Sync + 'static,
    {
        self.save_handler = Some(Arc::new(f));
    }

    pub async fn run(self) -> Result<(), Box<dyn Error>> {
        let forward = self
            .forward_handler
            .unwrap_or_else(|| Arc::new(|_| Err("forward handler not set".into())));
        let backward = self
            .backward_handler
            .unwrap_or_else(|| Arc::new(|_| Err("backward handler not set".into())));
        let save = self
            .save_handler
            .unwrap_or_else(|| Arc::new(|| Err("backward handler not set".into())));

        let app = Router::new()
            .route("/forward", post(forward_handler))
            .route("/backward", post(backward_handler))
            .route("/save", get(save_handler))
            .with_state(Arc::new(Handlers { forward, backward, save }));

        let addr = std::net::SocketAddr::from(([0, 0, 0, 0], self.port));
        println!("Listening on http://{}", addr);
        let listener = TcpListener::bind(addr).await?;
        serve(listener, app).await?;

        Ok(())
    }
}

struct Handlers {
    forward: HandlerFn,
    backward: HandlerFn,
    save: HandlerGetFn,
}

async fn save_handler(
    axum::extract::State(handlers): axum::extract::State<Arc<Handlers>>
) -> Result<String, (StatusCode, String)> {
    (handlers.save)().map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

async fn forward_handler(
    axum::extract::State(handlers): axum::extract::State<Arc<Handlers>>,
    Json(payload): Json<Value>,
) -> Result<String, (StatusCode, String)> {
    (handlers.forward)(payload).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

async fn backward_handler(
    axum::extract::State(handlers): axum::extract::State<Arc<Handlers>>,
    Json(payload): Json<Value>,
) -> Result<String, (StatusCode, String)> {
    (handlers.backward)(payload).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

/*
#[cfg(test)]
mod tests {}
*/
