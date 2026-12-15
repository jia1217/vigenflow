#pragma once

#include <boost/beast/http.hpp>

#include <string>

namespace server {

namespace http = boost::beast::http;

// A response sent in parts while the request runs: server-sent events over a chunked 200 response.
// The connection supplies it; a handler that uses it has answered the request, and the response it
// returns is not sent.
class EventStream {
public:
    virtual ~EventStream() = default;
    // Sends one event ("event: <name>\ndata: <data>\n\n"), with the response header before the
    // first. False once the client has gone; later events are dropped.
    virtual bool send(const std::string& name, const std::string& data) = 0;
    // True after the first event: the request's answer is the event stream.
    virtual bool started() const = 0;
};

// Route a single HTTP request and return a Beast response generator. Streamed requests
// ("stream": true on image generation and edits) answer through events instead.
http::message_generator handle_request(http::request<http::string_body>&& req, EventStream& events);

}  // namespace server
