#include "tcp_server.hpp"

#include "http_handlers.hpp"
#include "lora_list.hpp"
#include "server_config.hpp"

#include <boost/asio.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#endif

namespace beast = boost::beast;
namespace http = beast::http;
namespace net = boost::asio;
using tcp = net::ip::tcp;

namespace server {

namespace {

const char* bind_address() {
    const char* value = std::getenv("VGF_BIND_ADDRESS");
    return value && *value ? value : "127.0.0.1";
}

// Workers started while a socket is open must not inherit it: a kept worker would otherwise hold
// the listening port (and open connections) after the server has exited.
template <typename Socket>
void keep_from_workers(Socket& socket) {
#ifdef _WIN32
    SetHandleInformation(reinterpret_cast<HANDLE>(socket.native_handle()), HANDLE_FLAG_INHERIT, 0);
#else
    const int fd = socket.native_handle();
    const int flags = fcntl(fd, F_GETFD);
    if (flags >= 0) fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
#endif
}

// Server-sent events on the connection: a 200 text/event-stream header, then one chunk per event.
// Events may come from a worker's output thread, so writes are serialized.
class SocketEvents : public EventStream {
public:
    SocketEvents(tcp::socket& socket, unsigned version, bool keep_alive)
        : socket_(socket), version_(version), keep_alive_(keep_alive) {}

    bool send(const std::string& name, const std::string& data) override {
        std::lock_guard lock(mutex_);
        if (ec_) return false;
        if (!started_) {
            started_ = true;
            http::response<http::empty_body> res{http::status::ok, version_};
            res.set(http::field::content_type, "text/event-stream");
            res.set(http::field::cache_control, "no-cache");
            res.set("X-Accel-Buffering", "no");  // proxies: pass each event on as it comes
            res.keep_alive(keep_alive_);
            res.chunked(true);
            http::response_serializer<http::empty_body> serializer{res};
            http::write_header(socket_, serializer, ec_);
            if (ec_) return false;
        }
        const std::string text = "event: " + name + "\ndata: " + data + "\n\n";
        net::write(socket_, http::make_chunk(net::buffer(text)), ec_);
        return !ec_;
    }

    bool started() const override {
        std::lock_guard lock(mutex_);
        return started_;
    }

    // Ends the response: false if the connection failed.
    bool finish() {
        std::lock_guard lock(mutex_);
        if (!ec_) net::write(socket_, http::make_chunk_last(), ec_);
        return !ec_;
    }

private:
    tcp::socket& socket_;
    unsigned version_;
    bool keep_alive_;
    mutable std::mutex mutex_;
    bool started_ = false;
    beast::error_code ec_;
};

void do_session(tcp::socket socket) {
    beast::flat_buffer buffer;
    beast::error_code ec;

    for (;;) {
        http::request_parser<http::string_body> parser;
        parser.body_limit(52428800);

        http::read(socket, buffer, parser, ec);

        if (ec == http::error::end_of_stream) break;
        if (ec) {
            std::cerr << "read error: " << ec.message() << "\n";
            return;
        }

        http::request<http::string_body> request = parser.release();
        const bool keep_alive = request.keep_alive();

        SocketEvents events(socket, request.version(), keep_alive);
        auto response = handle_request(std::move(request), events);
        if (events.started()) {
            if (!events.finish()) return;  // the client left during the stream
            if (!keep_alive) break;
            continue;
        }
        beast::write(socket, std::move(response), ec);

        if (ec) {
            std::cerr << "write error: " << ec.message() << "\n";
            return;
        }
        if (!keep_alive) break;
    }

    socket.shutdown(tcp::socket::shutdown_send, ec);
}

// Address, default model, every available model's paths, steps, sizes and LoRAs, and the output folder.
void print_startup() {
    std::cout << "Default Model: " << config::default_model_id << "\n";
    for (const auto& model : config::models) {
        if (!model.available) continue;
        std::cout << "Model ID: " << model.id << "\n"
                  << "  run.exe: " << model.worker_exe << "\n"
                  << "  Weights Path: " << model.weights_path << "\n"
                  << "  NPU Files Path: " << model.npu_files_path << "\n"
                  << "  Supported steps: "
                  << config::supported_steps_text(model) << "\n"
                  << "  Sizes: "
                  << (model.video
                          ? "WIDTHxHEIGHT, " + std::to_string(config::video_spec(model).min_side) + ".." +
                                std::to_string(config::video_spec(model).max_side) + " in multiples of " +
                                std::to_string(config::video_spec(model).multiple)
                          : model.edits_image
                                ? std::to_string(config::kImageWidth) + "x" + std::to_string(config::kImageHeight)
                                : "WIDTHxHEIGHT, " + std::to_string(config::kMinImageSide) + ".." +
                                      std::to_string(config::kMaxImageSide) + " in multiples of " +
                                      std::to_string(config::kImageSideMultiple))
                  << "\n";
        try {
            if (const auto loras = read_loras(model)) {
                std::cout << "  LoRAs (* = on by default):";
                for (const auto& lora : *loras) std::cout << " " << lora.name << (lora.enabled ? "*" : "");
                std::cout << (loras->empty() ? " none listed\n" : "\n");
            }
        } catch (const std::exception& e) {
            std::cout << "  LoRAs: " << e.what() << "\n";
        }
    }
    std::cout << "Server running on http://" << bind_address() << ":" << config::port << "\n";
    std::cout << "Browser UI: http://127.0.0.1:" << config::port << "/\n";
    std::cout << "Image Output Dir: " << config::output_dir
              << (config::keep_images ? " (PNGs saved)" : " (temporary files removed after generation)") << "\n";

    if (!config::keep_images) {
        std::cout << "Image URLs: last " << config::kMemoryImageLimit << " images in memory; cleared on restart\n";
    }
}

}  // namespace

void run_server() {
    net::io_context ioc{1};
    tcp::acceptor acceptor{ioc};
    acceptor.open(tcp::v4());
    keep_from_workers(acceptor);
    acceptor.set_option(tcp::acceptor::reuse_address(true));
    beast::error_code bind_error;
    acceptor.bind({net::ip::make_address(bind_address()), config::port}, bind_error);
    if (bind_error == net::error::address_in_use) {
        throw std::runtime_error("port " + std::to_string(config::port) +
            " is already in use; choose another with --port PORT, or VGF_PORT=PORT ./start.sh");
    }
    if (bind_error) throw beast::system_error(bind_error, "bind");
    acceptor.listen();

    if (config::kVerboseConsole) {
        print_startup();
    } else {
        // The console shows only this address, timings and errors.
        std::cout << "Browser UI: http://127.0.0.1:" << config::port << "/\n" << std::flush;
    }

    for (;;) {
        tcp::socket socket{ioc};
        acceptor.accept(socket);
        keep_from_workers(socket);
        std::thread{do_session, std::move(socket)}.detach();
    }
}

}  // namespace server
