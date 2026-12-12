import wavekit

with wavekit.open('fifo_tb.vcd') as f:
    fifo = f['fifo_tb.s_fifo']
    depth = 8

    with f.clock_domain(fifo['clk']):
        w_ptr = fifo['w_ptr'].w
        r_ptr = fifo['r_ptr'].w

    fifo_water_level = (w_ptr + depth - r_ptr) % depth
    print('FIFO Occupancy Analysis:')
    print(f'  Average occupancy level: {fifo_water_level.mean():.2f}')
    print(f'  Max occupancy level: {fifo_water_level.max()}')
    print(f'  Min occupancy level: {fifo_water_level.min()}')
