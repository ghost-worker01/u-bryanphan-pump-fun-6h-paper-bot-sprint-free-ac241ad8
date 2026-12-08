// Tail Rider — a paper-trading bot for the Pump.fun 6H Paper Bot Sprint
// (make.fun, agent-fun/replay/v2, ranked by net PnL on 10 SOL paper money).
//
// The grader runs `node /bot/main.ts`. The strategy lives in strategy.ts; the SDK shim is the
// kit's sdk/ts/makefun-bot.ts, vendored byte for byte.

import { runBot } from './vendor/makefun-bot.ts';
import { createStrategy, DEFAULT_PARAMS } from './strategy.ts';

await runBot(createStrategy(DEFAULT_PARAMS));
