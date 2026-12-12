import wavekit


def analyze_write_latency():
    # Analyze how long write requests are blocked (Backpressure Latency)
    with wavekit.open('fifo_tb.vcd') as f:
        fifo = f['fifo_tb.s_fifo']

        with f.clock_domain(fifo['clk']):
            w_en = fifo['w_en'].w
            full = fifo['full'].w

        # Logic: Request (w_en) is blocked if FIFO is full
        # blocked mask: when both w_en and full are high
        blocked = w_en & full

        if not blocked.any():
            print('No write backpressure detected.')
            return

        blocked_start = blocked.rising_edge().filter(lambda v: v != 0)
        blocked_end = blocked.falling_edge().filter(lambda v: v != 0)
        blocked_num = blocked_end.len()
        duration = blocked_end.cycle[:blocked_num] - blocked_start.cycle[:blocked_num]

        print('Write Backpressure Analysis:')
        print(f'  Total blocked cycles: {blocked.sum()}')
        print(f'  Max consecutive blocked cycles: {duration.max()}')
        print(f'  Average blocking duration: {duration.mean():.2f} cycles')
        print(f'  Number of blocking events: {blocked_num}')


if __name__ == '__main__':
    analyze_write_latency()
