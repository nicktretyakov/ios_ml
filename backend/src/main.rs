use actix::{Actor, StreamHandler};
use actix_web::{web, App, HttpRequest, HttpResponse, HttpServer, Responder};
use actix_web_actors::ws;
use serde::{Deserialize, Serialize};
use std::sync::Mutex;

#[derive(Serialize, Deserialize, Clone)]
struct Message {
    id: i32,
    content: String,
    sender_id: i32,
}

#[derive(Serialize, Deserialize)]
struct Payment {
    amount: f64,
    user_id: i32,
}

struct AppState {
    messages: Mutex<Vec<Message>>,
}

async fn send_message(data: web::Data<AppState>, msg: web::Json<Message>) -> impl Responder {
    let mut messages = data.messages.lock().unwrap();
    messages.push(msg.into_inner());
    web::Json(serde_json::json!({"status": "Message sent"}))
}

async fn get_messages(data: web::Data<AppState>) -> impl Responder {
    let messages = data.messages.lock().unwrap();
    web::Json(messages.clone())
}

async fn process_payment(payment: web::Json<Payment>) -> impl Responder {
    web::Json(serde_json::json!({
        "status": "Payment processed",
        "amount": payment.amount,
        "user_id": payment.user_id
    }))
}

struct MyWebSocket;

impl MyWebSocket {
    fn new() -> Self {
        Self
    }
}

impl Actor for MyWebSocket {
    type Context = ws::WebsocketContext<Self>;
}

impl StreamHandler<Result<ws::Message, ws::ProtocolError>> for MyWebSocket {
    fn handle(&mut self, msg: Result<ws::Message, ws::ProtocolError>, ctx: &mut Self::Context) {
        match msg {
            Ok(ws::Message::Ping(msg)) => ctx.pong(&msg),
            Ok(ws::Message::Text(text)) => ctx.text(format!("Echo: {}", text)),
            Ok(ws::Message::Close(reason)) => ctx.close(reason),
            _ => (),
        }
    }
}

async fn ws_handler(req: HttpRequest, stream: web::Payload) -> Result<HttpResponse, actix_web::Error> {
    ws::start(MyWebSocket::new(), &req, stream)
}

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    let state = web::Data::new(AppState {
        messages: Mutex::new(vec![Message {
            id: 1,
            content: "Добро пожаловать в SuperApp!".to_string(),
            sender_id: 1,
        }]),
    });

    println!("Сервер запущен на http://127.0.0.1:8080");

    HttpServer::new(move || {
        App::new()
            .app_data(state.clone())
            .route("/send", web::post().to(send_message))
            .route("/messages", web::get().to(get_messages))
            .route("/payment", web::post().to(process_payment))
            .route("/ws", web::get().to(ws_handler))
    })
    .bind("127.0.0.1:8080")?
    .run()
    .await
}
