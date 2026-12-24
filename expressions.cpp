#include "third_party/exprtk/exprtk.hpp"
#include <cassert>
int main() {
    exprtk::symbol_table<double> symbols;
    exprtk::function_compositor<double> compositor(symbols);
    bool added = compositor.add(decltype(compositor)::function().name("lerp").expression("a*(c-b)+b;").vars("a","b","c"));
    assert(added);
    exprtk::expression<double> expression;
    expression.register_symbol_table(symbols);
    exprtk::parser<double> parser;
    assert(parser.compile("clamp(-2,0,1)+clamp(2,0,1)+lerp(0.25,2,6)",expression));
    assert(expression.value()==4);
}
