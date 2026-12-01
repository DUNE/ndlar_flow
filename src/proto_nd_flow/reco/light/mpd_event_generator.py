import numpy as np
import h5py
import os
import logging
from math import ceil

from h5flow.core import H5FlowGenerator
from h5flow import H5FLOW_MPI

import adc64format


class LightMPDEventGenerator(H5FlowGenerator):
    '''
        Light system event builder - converts multiple ADC64-formatted light files to an event-packed
        h5flow-readable format. Uses the ``adc64format`` library.

        Parameters:
         - ``wvfm_dset_name`` : ``str``, required, path to dataset to store raw waveforms
         - ``n_adcs`` : ``int``, number of ADC serial numbers (default = 2)
         - ``n_channels`` : ``int``, number of channels per ADC (default = 64)
         - ``sync_channel`` : ``int``, channel index to use for identifying sync events (default = 32)
         - ``sync_threshold`` : ``int``, threshold for identifying sync events (default = 5000) [ADC]
         - ``sync_buffer`` : ``int``, optional, number of events to scan to find the first sync for each event builder process, only relevant if using MPI
         - ``clock_timestamp_factor`` : ``float``, tick size for ``tai_ns`` in raw data [ns] (default = 0.625)
         - ``batch_size`` : ``int``, optional, number of events to buffer before initiating next loop iteration (default = 128)
         - ``sn_table`` : ``list`` of ``int``, optional, serial number of each ADC (determines order of the ADCs in the output data type,
            if not give order like in data file)
         - ``rwm_channel`` : ``[int,int]``, optional, RWM channel
         - ``max_tai_spread_ns`` : ``int``, optional, largest spread of the board times within an event for
            ``board_time_ok`` [ns] (default = 32, i.e. two 16 ns ticks)
         - ``repair_corrupted`` : ``bool``, optional, rebuild the samples of corrupted channels (default = False)

        Corrupted channels (``corrupted`` in the wvfm dataset, always filled):
            Valid samples are the 14-bit ADC code x 4, so their 2 lowest bits are always 0. In Run 3 some channels
            (only channels 16-47 of a board, fixed for a whole run) are read with the 16-bit word boundaries shifted
            by 2 bits in the serial stream: each stored word holds the 14 lowest bits of its own sample shifted up by
            2 (the top 2 bits of the true sample are lost from this word) and, in its 2 lowest bits, the top 2 bits of
            the PREVIOUS sample. A channel is flagged ``corrupted`` if any of its samples is not a multiple of 4.

            With ``repair_corrupted: True`` every sample t of a corrupted channel is rebuilt as::

                u_t  = sample_t & 0xFFFF                          (16-bit word)
                word = (u_t >> 2) | ((u_{t+1} & 3) << 14)         (top 2 bits taken from the NEXT word)

            and the channel is flagged ``repaired``. This is exact for every sample except the LAST one of the
            waveform, whose top 2 bits are in no stored word: for it the top 2 bits of the previous sample are
            used (the 2 lowest bits of the last word). This is exact as long as the last two samples have the same
            top 2 bits, i.e. differ by less than ~16 000 ADC, which holds whenever the waveform is back near its
            baseline at the end of the readout window. Validated on runs 1939 and 1942 (repaired baselines and noise
            equal to good channels, pulses up to 60 000 ADC consistent with the other channels of the light trap).
            ``clipped`` is computed after the repair.


        Generates a lightweight "event" dataset along with a dataset containing
        event-packed raw waveforms.

        Example config::

            flow:
                source: light_event_generator
                stages: []

            light_event_generator:
                classname: LightADC64EventGenerator
                path: module0_flow.reco.light.hdf5_event_generator
                dset_name: 'light/events'
                params:
                    wvfm_dset_name: 'light/wvfm'
                    n_adcs: 2
                    n_channels: 64
                    sync_channel: 32
                    sn_table:
                      - 175780172
                      - 175854781
                    batch_size: 128
                    utime_ms_window: 1000
                    tai_ns_window: 1000

        ``events`` datatype::

            id          u8,                     unique identifier per event
            event       i4,                     event number from source ROOT file
            sn          i4(n_adcs,),            serial number of adc
            ch          u1(n_adcs,n_channels),  channel id
            utime_ms    u8(n_adcs,n_channels),  unix time since epoch [ms]
            tai_ns      u8(n_adcs,n_channels),  time since PPS [ns]
            wvfm_valid  u1(n_adcs,n_channels),  boolean indicator if channel is present in event
            trig_type   u1                      trigger type 0:threshold 1: beam
            n_dev       u1                      number of boards in the event (raw event header)
            time_flag   u1(n_adcs,)             per-board time flag from the raw time block (0 if the board is missing)
            tai_spread_ns u4                    max - min of tai_ns over the boards present [ns] (normally 0 or 16)
            board_time_ok u1                    1 if all n_adcs boards are present (n_dev == n_adcs) and
                                                tai_spread_ns <= max_tai_spread_ns

        ``wvfm`` datatype::

            samples     i2(n_adc,n_channels,n_samples), sample 10-bit ADC value (lowest 6 bits are not used)
            clipped     ?(n_adc,n_channels),            boolean indicator if any samples are saturated
            corrupted   ?(n_adc,n_channels),            True if any raw sample is not a multiple of 4 (see above)
            repaired    ?(n_adc,n_channels),            True if the samples were rebuilt (repair_corrupted: True)
    '''
    defaults = dict(
        n_adcs = 8,
        n_channels = 64,
        batch_size = 64,
        sync_channel = 0,
        sync_threshold = 40000,
        sync_buffer = 200,
        clock_timestamp_factor = 1.0,
        utime_ms_window = 1000,
        tai_ns_window = 1000,
        rwm_channel = [],
        rwm_threshold = 10000,
        max_tai_spread_ns = 32,
        repair_corrupted = False
        )

    def event_dtype(self): return np.dtype([
        ('id', 'u8'),  # unique identifier
        ('event', 'i4'),  # event number in data file
        ('sn', 'i4', (self.n_adcs,)),  # adc serial number
        #('ch', 'u1', (self.n_adcs, self.n_channels)),  # channel number
        ('utime_ms', 'u8', (self.n_adcs,)),  # unix time [ms since epoch]
        ('tai_ns', 'u8', (self.n_adcs,)),  # time since PPS [ns]
        ('wvfm_valid', 'u1', (self.n_adcs, self.n_channels)),  # boolean, 1 if channel present in event
        ('trig_type', 'u1'), #trigger type 0:threshold 1: beam
        ('n_dev', 'u1'),  # number of boards in the event (raw event header)
        ('time_flag', 'u1', (self.n_adcs,)),  # per-board time flag from the raw data (0 if board missing)
        ('tai_spread_ns', 'u4'),  # max - min of tai_ns over the boards present [ns]
        ('board_time_ok', 'u1')  # 1 if all boards present and tai_spread_ns <= max_tai_spread_ns
        ])

    def wvfm_dtype(self): return np.dtype([
        ('samples', 'i2', (self.n_adcs, self.n_channels, self.n_samples)),  # sample value
        ('clipped', '?', (self.n_adcs, self.n_channels)),  # boolean indicator if any samples are saturated
        ('corrupted', '?', (self.n_adcs, self.n_channels)),  # any raw sample not a multiple of 4 (2-bit word shift)
        ('repaired', '?', (self.n_adcs, self.n_channels))  # samples rebuilt (repair_corrupted)
    ])

    @staticmethod
    def repair_shifted_words(voltage):
        '''
        Rebuilds waveforms read with the 16-bit word boundaries shifted by 2 bits (see the class docstring).

        :param voltage: ``int16`` array (..., n_samples) of corrupted waveforms
        :returns: ``int16`` array of the same shape. Exact except for the last sample, whose top 2 bits are taken
            from the previous sample (the 2 lowest bits of the last word).
        '''
        u = voltage.astype(np.int32) & 0xFFFF
        top = np.concatenate([u[..., 1:] & 3, u[..., -1:] & 3], axis=-1)
        word = ((u >> 2) | (top << 14)) & 0xFFFF
        return np.where(word >= 32768, word - 65536, word).astype(np.int16)

    def __init__(self, **params):
        super(LightMPDEventGenerator, self).__init__(**params)

        # set up parameters
        for key,val in self.defaults.items():
            setattr(self, key, params.get(key,val))
        self.n_samples = 0

        self.wvfm_dset_name = params['wvfm_dset_name']
        self.event_dset_name = self.dset_name


        self.input_file = adc64format.MPDReader(self.input_filename,self.n_adcs)
        self.input_file.open()
        # Read run info
        _, self.nbytes_runinfo, self.runinfo =adc64format.mpd_parse_run_start(self.input_file.stream)
        # use the first file for the event reference
        _, self.chunk_size, test_event = adc64format.mpd_parse_chunk(self.input_file.stream)
        self.chunk_size = np.uint64(self.chunk_size) # prevent overflow w/ large files and numpy2
        if any(dev_data is None for dev_data in test_event['data']):
            print("First event corrupted, check second event")
            _, self.chunk_size, test_event = adc64format.mpd_parse_chunk(self.input_file.stream)
        if any(dev_data is None for dev_data in test_event['data']):
            print("Second event also corrupted, assuming all events are corrupted")
            print("Parsing only valid ADCs")
            self.valid_adc_index = [index for index, value in enumerate(test_event['data']) if value is not None]
            if not self.valid_adc_index:
                raise ValueError("No valid ADCs found")
        else:
            self.valid_adc_index = range(len(test_event['data']))
        self.first_valid_adc = self.valid_adc_index[0]
        ndevices = len(test_event['data'])
        total_length_b = self.input_file.stream.seek(0, 2)-self.nbytes_runinfo
        self.input_file.reset()
        self.n_samples = test_event['data'][self.first_valid_adc].dtype['voltage'].shape[-1]

        if 'sn_table' in params:
            self.sn_table = [int(value,16) for value in params['sn_table']]
        else:
            self.sn_table = [device["serial"].item() for device in test_event["device"]]

        #Positions in #chunks/events (not bytes)
        self.end_position = total_length_b // self.chunk_size if self.end_position is None else min(self.end_position, total_length_b // self.chunk_size)
        self.start_position = 0 if self.start_position is None else self.start_position
        self.curr_position = self.start_position

        # skip to start position
        self.input_file.stream.seek(self.nbytes_runinfo, 0)
        self.input_file.skip(self.start_position)

    def __len__(self):
        return (self.end_position - self.start_position) // (self.batch_size)

    def finish(self):
        self.input_file.close()
        super(LightMPDEventGenerator, self).finish()

    def init(self):
        super(LightMPDEventGenerator, self).init()

        # fix dataset dtypes
        self.event_dtype = self.event_dtype()
        self.wvfm_dtype = self.wvfm_dtype()

        # initialize data objects
        self.data_manager.create_dset(self.event_dset_name, dtype=self.event_dtype)
        self.data_manager.create_dset(self.wvfm_dset_name, dtype=self.wvfm_dtype)
        self.data_manager.create_ref(self.event_dset_name, self.wvfm_dset_name)
        params = dict([(key,getattr(self,key)) for key in self.defaults])
        params['sn_table'] = self.sn_table
        params['n_samples'] = self.n_samples
        self.data_manager.set_attrs(self.event_dset_name,
                                    classname=self.classname,
                                    class_version=self.class_version,
                                    start_position=self.start_position,
                                    end_position=self.end_position,
                                    input_filename=self.input_filename,
                                    wvfm_dset_name=self.wvfm_dset_name,
                                    **params
                                    )

    def finish(self):
        super(LightMPDEventGenerator, self).finish()
        self.input_file.close()

    @staticmethod
    def valid_array(arr):
        return arr is not None

    def next(self):
        matched_events = None
        if self.rank == 0:
            # only read from single process
            matched_events = self.input_file.next(self.batch_size)
        # format events into output shape / structure
        if matched_events is not None:
            # create new event array / waveform array
            nevents = len(matched_events)
            event_arr = np.zeros(nevents, dtype=self.event_dtype)
            wvfm_arr = np.zeros(nevents, dtype=self.wvfm_dtype)
            for ievent,events in enumerate(matched_events):
                if not events:
                    continue
                event = events['event']
                data = [np.array(events['data'][index]) for index in self.valid_adc_index]
                device = np.array([events['device'][index] for index in self.valid_adc_index])
                time = np.array([events['time'][index] for index in self.valid_adc_index])
                event_arr[ievent]['event'] = event['event'][0]
                event_arr[ievent]['n_dev'] = event['n_dev'][0]
                for iadc, sn in enumerate(self.sn_table):
                    data_index = np.where(device["serial"] == sn)[0]
                    if len(data_index):
                        channels = data[data_index.item()]['channel']
                        event_arr[ievent]['sn'][iadc] = device[data_index.item()]['serial'][0]
                        event_arr[ievent]['utime_ms'][iadc] = event['unix_ms'][0]
                        # integer arithmetic: tai_s * 1e9 in float64 is rounded to 256 ns steps at ~1.8e18 ns
                        event_arr[ievent]['tai_ns'][iadc] = (np.uint64(time[data_index.item()]['tai_s'][0]) * np.uint64(1_000_000_000)
                                                             + np.uint64(time[data_index.item()]['tai_ns'][0]))
                        event_arr[ievent]['time_flag'][iadc] = time[data_index.item()]['flag'][0]
                        event_arr[ievent]['wvfm_valid'][iadc, channels] = True
                        voltage = data[data_index.item()]['voltage']
                        # Check for corrupted channels (2-bit word shift: samples not multiples of 4) and repair
                        corrupted = np.any(voltage % 4 != 0, axis=-1)
                        wvfm_arr[ievent]['corrupted'][iadc, channels] = corrupted
                        if self.repair_corrupted and corrupted.any():
                            voltage = voltage.copy()
                            voltage[corrupted] = self.repair_shifted_words(voltage[corrupted])
                            wvfm_arr[ievent]['repaired'][iadc, channels] = corrupted
                        wvfm_arr[ievent]['samples'][iadc, channels] = voltage
                        # Check for clipping (ADC saturation at max value ~32764), after the repair
                        wvfm_arr[ievent]['clipped'][iadc, channels] = np.any(np.abs(voltage) >= 32764, axis=-1)
                    else:
                        print("ADC", hex(sn)," not found")

            # apply different clock frequency (only if != 1: the float multiplication would round tai_ns to 256 ns again)
            if self.clock_timestamp_factor != 1:
                event_arr['tai_ns'] = (event_arr['tai_ns'] * self.clock_timestamp_factor).astype(event_arr.dtype['tai_ns'].base)

            # consistency of the boards within each event: spread of the board times (boards present: sn != 0)
            present = event_arr['sn'] != 0
            t = event_arr['tai_ns'].astype(np.int64)
            t_max = np.where(present, t, np.iinfo(np.int64).min).max(axis=-1)
            t_min = np.where(present, t, np.iinfo(np.int64).max).min(axis=-1)
            event_arr['tai_spread_ns'] = np.where(present.any(axis=-1), t_max - t_min, 0).clip(0, np.iinfo(np.uint32).max)
            event_arr['board_time_ok'] = ((event_arr['n_dev'] == self.n_adcs) & present.all(axis=-1)
                                          & (event_arr['tai_spread_ns'] <= self.max_tai_spread_ns)).astype(int)

            # mask off any totally empty events
            mask = np.any(event_arr['wvfm_valid'], axis=(-1,-2))
            event_arr = event_arr[mask]
            wvfm_arr = wvfm_arr[mask]

            # mask off any extraneous events
            if self.curr_position + len(event_arr) > self.end_position:
                mask = self.curr_position + np.arange(len(event_arr)) < self.end_position
                event_arr = event_arr[mask]
                wvfm_arr = wvfm_arr[mask]
            self.curr_position += len(event_arr)
        else:
            event_arr = np.empty((0,), dtype=self.event_dtype)
            wvfm_arr = np.empty((0,), dtype=self.wvfm_dtype)

        # tag beam events using the RWM: peak-to-peak of the RWM waveform above rwm_threshold, independent of the
        # pulse polarity (the Run 3 RWM pulse is negative: baseline ~ -2100 ADC, pulses down to ~ -32300 ADC).
        # Cast to int32 first: the peak-to-peak of int16 samples can exceed the int16 range and wrap around.
        if self.rwm_channel != []:
            rwm_wvfm = wvfm_arr["samples"][:, *self.rwm_channel, :].astype(np.int32)
            event_arr['trig_type'] = (np.ptp(rwm_wvfm, axis=-1) > self.rwm_threshold).astype(int)

        # write event to file
        event_slice = self.data_manager.reserve_data(self.event_dset_name, len(event_arr))
        event_arr['id'] = np.arange(event_slice.start, event_slice.stop)
        self.data_manager.write_data(self.event_dset_name, event_slice, event_arr)

        self.data_manager.reserve_data(self.wvfm_dset_name, event_slice)
        self.data_manager.write_data(self.wvfm_dset_name, event_slice, wvfm_arr)

        # set up references
        #   just event -> wvfm 1:1 refs
        ref = np.c_[event_arr['id'], event_arr['id']]
        self.data_manager.write_ref(self.event_dset_name, self.wvfm_dset_name, ref)

        # if using MPI, divy up data across processes
        if H5FLOW_MPI:
            event_slice = self.comm.bcast(event_slice)
            n = ceil((event_slice.stop - event_slice.start) / self.size)
            start = event_slice.start + self.rank * n
            stop = min(event_slice.stop, event_slice.start + (self.rank+1) * n)
            event_slice = slice(start, stop)

        if len(event_arr):
            return event_slice
        return H5FlowGenerator.EMPTY
