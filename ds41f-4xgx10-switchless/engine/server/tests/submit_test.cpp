// The SUBMIT wire's four request combinations, engine side, no device: (steer 0/1) x (prediction 0/1).
// The header is the only input submit_wire reads, so no socket or frame buffers are needed.
// Build: g++ -std=c++17 -I engine engine/server/tests/submit_test.cpp -o submit_test
#include <cstdio>
#include <cstring>

#include "common/frontend_protocol.h"

static int fails = 0;
static void check(bool ok, const char* what) {
  if (!ok) std::fprintf(stderr, "submit_test: %s\n", what), ++fails;
}

// The stock prediction frame, written field by field: upstream's layout, not this struct's.
static void upstream_stock_prediction(uint8_t (&b)[72]) {
  std::memset(b, 0, sizeof b);
  auto u32 = [&](int at, uint32_t v) { std::memcpy(b + at, &v, 4); };
  u32(44, 100);           // max_new_tokens
  u32(48, 2 | 16);        // FLAG_KEEP | FLAG_PREDICTION
  u32(60, 1);             // n_stop_ids
  u32(64, 3);             // n_prompt
  u32(68, 2);             // reserved: the prediction count
}

int main() {
  static_assert(sizeof(fe::SubmitHeader) == 72);
  static_assert(offsetof(fe::SubmitHeader, flags) == 48);
  static_assert(offsetof(fe::SubmitHeader, n_prompt) == 64);
  static_assert(offsetof(fe::SubmitHeader, reserved) == 68);

  for (int steer = 0; steer < 2; ++steer) {
    for (int pred = 0; pred < 2; ++pred) {
      fe::SubmitHeader h{};
      h.max_new_tokens = 100;
      h.flags = fe::kFlagKeep | (pred ? fe::kFlagPrediction : 0) | (steer ? fe::kFlagSteer : 0);
      h.n_stop_ids = 1;
      h.n_prompt = 3;
      h.reserved = pred ? 2 : 0;  // a count only means something under kFlagPrediction
      fe::SubmitWire w{};
      const bool ok = fe::submit_wire(h, &w);
      check(ok, "a legal count parses");
      check(w.steer == (steer != 0), "the steer bit follows kFlagSteer alone");
      check(w.prediction == (pred != 0), "the prediction bit follows kFlagPrediction alone");
      check(w.n_prediction == (pred ? 2u : 0u), "reserved is read only under kFlagPrediction");
      if (steer && pred) check(h.reserved == 2, "a steer+prediction frame keeps its reserved word");
      if (steer == 0 && pred == 1) {
        uint8_t up[72];
        upstream_stock_prediction(up);
        check(std::memcmp(&h, up, sizeof up) == 0, "a stock prediction header is upstream's bytes");
      }
    }
  }

  fe::SubmitHeader big{};
  big.flags = fe::kFlagPrediction;
  big.reserved = fe::kMaxPrediction + 1;
  fe::SubmitWire w{};
  check(!fe::submit_wire(big, &w), "a count past kMaxPrediction is refused");

  if (fails) return 1;
  std::puts("submit_test: ok");
  return 0;
}
