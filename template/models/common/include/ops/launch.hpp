#pragma once
// Start one NPU run, do `during` on the CPU while it runs, then wait for it.
#include <stdexcept>
#include <string>
#include "ops/typedef.hpp"

template <class App, class A, class B, class C, class During>
void launch(App& app, buffer<A>& a, buffer<B>& b, buffer<C>& c, const char* name, During&& during) {
    auto run = app.create_run(a, b, c);
    run.start();
    during();
    if (const auto state = run.wait(); state != ERT_CMD_STATE_COMPLETED)
        throw std::runtime_error(std::string("NPU run did not complete: ") + name + ", status " + std::to_string(state));
}
template <class App, class A, class B, class C>
void launch(App& app, buffer<A>& a, buffer<B>& b, buffer<C>& c, const char* name) {
    launch(app, a, b, c, name, [] {});
}
