import numpy as np
import h5py
import os
import logging
from math import ceil

from h5flow.core import H5FlowGenerator
from h5flow import H5FLOW_MPI

import adc64format

try:  # only used in error messages
    from importlib.metadata import version as _package_version
    _ADC64FORMAT_VERSION = _package_version('adc64format')
except Exception:
    _ADC64FORMAT_VERSION = '(version unknown)'

# sync words of the MPD raw format (adc64format.mpd_format_reader)
RUN_START_SYNCS = (0x72617453, 0x67654246)  # 'Star', file begin
RUN_STOP_SYNCS = (0x706f7453, 0x646e4546)  # 'Stop', file end
EVENT_SYNC = 0x2a50d5af
JSON_SYNC = 0x4e4f534a


class LightMPDEventGenerator(H5FlowGenerator):
    '''
        Light system event builder for the Run 3 MPD raw format: reads one MPD file, in which the DAQ event builder
        has already merged the data of all ADC64 boards into each event, and writes an event-packed h5flow format.
        Uses the ``adc64format`` library (``MPDReader``).

        Generates a lightweight "event" dataset along with a dataset containing event-packed raw waveforms
        (1:1 references).

        Parameters:
         - ``wvfm_dset_name`` : ``str``, required, path of the dataset for the raw waveforms
         - ``sn_table`` : ``list`` of serial numbers (hex string or int), required (from the yaml), one per ADC
            (``n_adcs`` entries): the position in the list is the ADC index in the output, hence the channel -> detector
            mapping. The device blocks of each raw event are matched to it by their serial number.
         - ``n_adcs`` : ``int``, number of ADC boards (default = 8)
         - ``n_channels`` : ``int``, number of channels per board (default = 64)
         - ``batch_size`` : ``int``, optional, number of raw events read per loop iteration (default = 64)
         - ``clock_timestamp_factor`` : ``float``, optional, factor applied to ``tai_ns`` (default = 1.0: the MPD time
            block is already in ns; only applied if != 1, as the float product rounds the ns)
         - ``rwm_channel`` : ``[int, int]``, optional, ``[adc, channel]`` of the beam RWM signal (default = []: no tag)
         - ``rwm_threshold`` : ``int``, optional, peak-to-peak of the RWM waveform above which ``trig_type`` = 1
            [ADC] (default = 10000)
         - ``max_tai_spread_ns`` : ``int``, optional, largest spread of the board times within an event for
            ``board_time_ok`` [ns] (default = 32, i.e. two 16 ns ticks)
         - ``repair_corrupted`` : ``bool``, optional, rebuild the samples of corrupted channels (default = False)
         - ``skip_incomplete_events`` : ``bool``, optional, do not write events in which a board of ``sn_table`` has
            no data (default = False: such events are written with the slot of the board empty)
         - ``allow_missing_boards`` : ``list`` of serial numbers (hex string or int), optional, boards that may be
            missing without skipping the event, e.g. a board known to be off for the run (default = [])
         - ``abort_if_first_n_skipped`` : ``int``, optional, stop with an error if this many events were skipped before
            the first event was written, e.g. a dead board (default = 100)
         - ``max_skip_warnings`` : ``int``, optional, number of skipped events reported one by one in the log, the
            others are only counted (default = 10)

        Missing boards:
            A board can be missing from an event in two ways in the raw file: no device block at all (``n_dev`` <
            ``n_adcs``), or an empty device block (payload <= 20 bytes, returned as ``None`` by ``adc64format``, its
            serial number is then unknown). A board of ``sn_table`` is missing if no device block with data has its
            serial number. With ``skip_incomplete_events: True`` such events are not written (the output ``id`` stays
            contiguous, ``event`` keeps the raw event number), unless all missing boards are in
            ``allow_missing_boards``. The first ``max_skip_warnings`` skipped events are logged with their raw event
            number, and a summary warning is logged at the end of the job. If no event could be written (or the
            first ``abort_if_first_n_skipped`` events were all skipped) the job stops with an error that explains how to
            process the file without the board (``allow_missing_boards``). Events in which a present board read a
            different set of channels (channel mask) than in its first event are kept (see ``wvfm_valid``) and counted.
            The event loop reads until the run-stop record or the end of the file (event sizes may differ), and a file
            without events (only a run-stop record) gives an empty output with a warning.

            Attributes of the event dataset, written at the end of the job:
             - ``n_events_read`` : raw events read (from ``start_position``)
             - ``n_events_written`` : events written
             - ``n_events_skipped_missing_board`` : events skipped (``skip_incomplete_events``)
             - ``n_events_board_missing`` : ``(n_adcs,)`` events in which each board was missing (kept or skipped)
             - ``channel_mask`` : ``(n_adcs,)`` 64-bit mask of the channels read by each board in its first event
               (bit i = channel i, 0 if the board never had data)
             - ``n_events_channel_mask_changed`` : ``(n_adcs,)`` events in which the mask of a board differed
            ``end_position`` is -1 if the file is read to the end.

            With ``adc64format`` 0.1.4 and numpy >= 2, an empty device block makes ``adc64format`` itself crash; the job
            then stops with an error that gives the byte position of the event and the fix in ``adc64format``.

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

        Example config (``yamls/proto_nd_flow/reco/light/LightMPDEventGenerator_Run3.yaml``, shortened)::

            flow:
                source: light_event_generator

            light_event_generator:
                classname: LightMPDEventGenerator
                path: proto_nd_flow.reco.light.mpd_event_generator
                dset_name: 'light/events'
                params:
                    wvfm_dset_name: 'light/wvfm'
                    n_adcs: 8
                    n_channels: 64
                    sn_table: ['0xcd94138', '0xcd8d648', '0x2650b3ff', '0x264bd8ff',
                               '0x0cd8d636', '0x26517dff', '0x0f224192', '0x25b771ff']
                    batch_size: 12
                    rwm_channel: [0, 18]
                    rwm_threshold: 10000
                    repair_corrupted: True
                    skip_incomplete_events: True

        ``events`` datatype::

            id            u8                      unique identifier per event (contiguous, also with skipped events)
            event         i4                      event number in the raw MPD file
            sn            i4(n_adcs,)             serial number of each board (0 if the board is missing)
            utime_ms      u8(n_adcs,)             unix time of the event [ms]; one value per event in the raw data,
                                                  copied to every board present
            tai_ns        u8(n_adcs,)             TAI time of each board [ns] (tai_s * 1e9 + tai_ns, exact integer;
                                                  TAI = UTC + 37 s)
            wvfm_valid    u1(n_adcs,n_channels)   1 if the channel was read out in the event
            trig_type     u1                      1 = beam (RWM peak-to-peak > rwm_threshold),
                                                  0 = sum ADC trigger or another trigger source
            n_dev         u1                      number of device blocks in the raw event (counted by adc64format)
            time_flag     u1(n_adcs,)             per-board time flag from the raw time block (0 if the board is missing)
            tai_spread_ns u4                      max - min of tai_ns over the boards present [ns] (normally 0 or 16)
            board_time_ok u1                      1 if all n_adcs boards are present (n_dev == n_adcs) and
                                                  tai_spread_ns <= max_tai_spread_ns

        ``wvfm`` datatype::

            samples     i2(n_adcs,n_channels,n_samples)  raw samples: 14-bit ADC code x 4 (2 lowest bits 0)
            clipped     ?(n_adcs,n_channels)             True if any |sample| >= 32764 (saturation), after the repair
            corrupted   ?(n_adcs,n_channels)             True if any raw sample is not a multiple of 4 (see above)
            repaired    ?(n_adcs,n_channels)             True if the samples were rebuilt (repair_corrupted: True)
    '''
    defaults = dict(
        n_adcs = 8,
        n_channels = 64,
        batch_size = 64,
        clock_timestamp_factor = 1.0,
        rwm_channel = [],
        rwm_threshold = 10000,
        max_tai_spread_ns = 32,
        repair_corrupted = False,
        skip_incomplete_events = False,
        allow_missing_boards = [],
        abort_if_first_n_skipped = 100,
        max_skip_warnings = 10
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
        # sample value (h5py does not accept a 0-length axis: 1 placeholder sample if the file has no events)
        ('samples', 'i2', (self.n_adcs, self.n_channels, max(self.n_samples, 1))),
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
        self.allow_missing_boards = [self._as_serial(value) for value in self.allow_missing_boards]

        self.wvfm_dset_name = params['wvfm_dset_name']
        self.event_dset_name = self.dset_name

        # board order: required from the yaml (the order of the device blocks in the file is not guaranteed, and the
        # ADC index sets the channel -> detector mapping downstream)
        if 'sn_table' not in params:
            raise ValueError(f'{self.classname}: sn_table is required (it fixes the ADC order, hence the channel -> '
                             'detector mapping). Give the serial number of each ADC in the yaml.')
        self.sn_table = [self._as_serial(value) for value in params['sn_table']]
        if len(self.sn_table) != self.n_adcs:
            raise ValueError(f'{self.classname}: sn_table has {len(self.sn_table)} entries, n_adcs is {self.n_adcs}')

        self.input_file = adc64format.MPDReader(self.input_filename,self.n_adcs)
        self.input_file.open()
        self.file_size_b = self.input_file.stream.seek(0, 2)
        self.input_file.stream.seek(0, 0)

        # a file can contain no events at all (e.g. only a run-stop record when the DAQ stopped immediately)
        self.file_has_events = self._starts_with_run_start()
        n_bytes_first_event = None
        if self.file_has_events:
            _, self.nbytes_runinfo, self.runinfo = adc64format.mpd_parse_run_start(self.input_file.stream)
            # n_samples from the first device block with data (all boards have the same waveform length, checked
            # when the waveforms are stored). A board missing in every event does not prevent this; missing boards
            # are handled per event in next(), not here.
            while not self._at_end_of_data():
                _, n_bytes, chunk = self._read_chunk_safely(
                    lambda: adc64format.mpd_parse_chunk(self.input_file.stream))
                n_bytes_first_event = n_bytes if n_bytes_first_event is None else n_bytes_first_event
                first_data = next((dev_data for dev_data in chunk['data'] if dev_data is not None), None)
                if first_data is not None:
                    self.n_samples = first_data.dtype['voltage'].shape[-1]
                    break
            if self.n_samples == 0:
                logging.warning(f'{self.classname}: no board with data in {self.input_filename}')
        else:
            self.nbytes_runinfo = 0
            logging.warning(f'{self.classname}: no run-start record in {self.input_filename}, the file contains no events')

        # number of events in the file, only used for the progress bar: the size of the first event can differ from the
        # others (missing boards), so the loop itself reads until the end of the file (or end_position)
        self.n_events_estimate = ((self.file_size_b - self.nbytes_runinfo) // n_bytes_first_event
                                  if n_bytes_first_event else 0)

        # Positions in raw events (not bytes), counting every event read, kept or skipped
        self.start_position = 0 if self.start_position is None else self.start_position
        self.curr_position = self.start_position

        # bookkeeping of missing boards / channel masks, reported at the end and stored as attributes of the event dset
        self.n_events_read = 0
        self.n_events_written = 0
        self.n_events_skipped = 0
        self.n_events_board_missing = np.zeros(len(self.sn_table), dtype=np.int64)  # per board, kept or skipped
        self.channel_mask = np.zeros(len(self.sn_table), dtype=np.uint64)  # bit_mask of the first event with the board
        self.n_events_channel_mask_changed = np.zeros(len(self.sn_table), dtype=np.int64)

        # skip to start position (reset() also initialises the reader's internal state used by close())
        self.input_file.reset()
        self.input_file.stream.seek(self.nbytes_runinfo, 0)
        if self.file_has_events:
            n_skipped = self._skip_raw_events(self.start_position)
            if n_skipped < self.start_position:
                logging.warning(f'{self.classname}: start_position {self.start_position} is beyond the end of the file '
                                f'({n_skipped} events)')

    def __len__(self):
        # only used for the progress bar (estimate, see __init__)
        n_events = self.n_events_estimate - self.start_position
        if self.end_position is not None:
            n_events = min(n_events, self.end_position - self.start_position)
        return max(n_events, 0) // self.batch_size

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
                                    end_position=-1 if self.end_position is None else self.end_position,  # -1: end of file
                                    input_filename=self.input_filename,
                                    wvfm_dset_name=self.wvfm_dset_name,
                                    **params
                                    )

    def finish(self):
        counts = dict(
            n_events_read=self.n_events_read,
            n_events_written=self.n_events_written,
            n_events_skipped_missing_board=self.n_events_skipped,
            n_events_board_missing=self.n_events_board_missing,
            channel_mask=self.channel_mask,
            n_events_channel_mask_changed=self.n_events_channel_mask_changed,
            )
        if H5FLOW_MPI:
            counts = self.comm.bcast(counts)  # only rank 0 reads the file; attributes are written collectively
        if self.rank == 0:
            self._log_summary()
        self.data_manager.set_attrs(self.event_dset_name, **counts)
        super(LightMPDEventGenerator, self).finish()
        self.input_file.close()

    @staticmethod
    def valid_array(arr):
        return arr is not None

    @staticmethod
    def _as_serial(value):
        ''' Board serial number from the yaml: hex string ('0x0f224192') or int '''
        return int(value, 16) if isinstance(value, str) else int(value)

    def _starts_with_run_start(self):
        ''' True if the file starts with a run-start record (files with only a run-stop record contain no events) '''
        stream = self.input_file.stream
        position = stream.tell()
        header = stream.read(4)
        stream.seek(position, 0)
        if len(header) < 4:
            return False
        sync = int(np.frombuffer(header, dtype='u4')[0])
        if sync in RUN_START_SYNCS:
            return True
        if sync in RUN_STOP_SYNCS:
            return False
        raise ValueError(f'{self.classname}: {self.input_filename} does not start with a run-start or run-stop record '
                         f'(first word {hex(sync)})')

    def _at_end_of_data(self):
        ''' True at the end of the file or at the run-stop record (does not move the stream) '''
        stream = self.input_file.stream
        position = stream.tell()
        if position + 8 > self.file_size_b:
            return True
        sync = int(np.frombuffer(stream.read(4), dtype='u4')[0])
        stream.seek(position, 0)
        return sync in RUN_STOP_SYNCS

    def _skip_raw_events(self, n_events):
        ''' Skip n_events events using only their headers (event sizes may differ). Returns the number skipped. '''
        stream = self.input_file.stream
        n_skipped = 0
        while n_skipped < n_events and not self._at_end_of_data():
            sync, size = np.frombuffer(stream.read(8), dtype='u4')
            if sync == JSON_SYNC:  # JSON block between events
                stream.seek(int(size), 1)
                continue
            if sync != EVENT_SYNC:
                raise ValueError(f'{self.classname}: event header not found while skipping to start_position '
                                 f'(word {hex(int(sync))} at byte {stream.tell() - 8})')
            stream.seek(int(size), 1)
            n_skipped += 1
        return n_skipped

    def _read_chunk_safely(self, read_function):
        ''' Call an adc64format read; turn its crash on an empty device block (numpy >= 2) into an explicit error.
        The stream is then in the middle of an event, so the event cannot be skipped: the job stops. '''
        position_b = self.input_file.stream.tell()
        try:
            return read_function()
        except TypeError as err:
            if '0-dimensional' not in str(err):
                raise  # a different TypeError: do not hide it
            raise RuntimeError(
                f'{self.classname}: adc64format could not parse the event starting at byte {position_b} of '
                f'{self.input_filename}: probably an empty device block (a board sent no data). adc64format '
                f'{_ADC64FORMAT_VERSION} fails on it with numpy >= 2 (int() of a 1-element array in mpd_parse_device; '
                'fix: int(device_payload_size[0])). Update adc64format to a fixed version, or use numpy < 2.') from err

    def _read_raw_events(self, n_events):
        ''' Read up to n_events events, stopping at the end of the data (the run-stop record or the end of the file) '''
        raw_events = []
        for _ in range(n_events):
            if self._at_end_of_data():
                break
            raw_event = self._read_chunk_safely(lambda: self.input_file.next(1)[0])
            if not raw_event:
                break
            raw_events.append(raw_event)
        return raw_events

    def _missing_board_message(self):
        ''' Text listing the boards missing so far and how to process a file without a board '''
        missing = [f'{hex(sn)} (ADC {iadc}) in {n} events'
                   + (' (in allow_missing_boards: these events are kept)' if sn in self.allow_missing_boards else '')
                   for iadc, (sn, n) in enumerate(zip(self.sn_table, self.n_events_board_missing)) if n > 0]
        return (f'{self.classname}: {self.n_events_skipped} / {self.n_events_read} events skipped because not all '
                f'boards had data ({self.input_filename})\n'
                f'  missing: {"; ".join(missing)}\n'
                '  If a board was known to be off, process the file without it by adding its serial number to '
                'allow_missing_boards in the yaml (e.g. LightMPDEventGenerator_Run3.yaml): its slot stays empty '
                '(wvfm_valid = 0, sn = 0).')

    def _log_summary(self):
        ''' End-of-job warnings: skipped events, missing boards (kept events), changed channel masks '''
        if self.n_events_skipped > 0:
            logging.warning(self._missing_board_message())
        elif self.n_events_board_missing.any():
            missing = [f'{hex(sn)} (ADC {iadc}) in {n} events' for iadc, (sn, n)
                       in enumerate(zip(self.sn_table, self.n_events_board_missing)) if n > 0]
            logging.warning(f'{self.classname}: events kept with missing boards (allow_missing_boards or '
                            f'skip_incomplete_events: False): {"; ".join(missing)}')
        if self.n_events_channel_mask_changed.any():
            changed = [f'{hex(sn)} (ADC {iadc}) in {n} events' for iadc, (sn, n)
                       in enumerate(zip(self.sn_table, self.n_events_channel_mask_changed)) if n > 0]
            logging.warning(f'{self.classname}: channel mask different from the first event (events kept, see '
                            f'wvfm_valid): {"; ".join(changed)}')

    def _build_events(self, raw_events):
        ''' Fill the event and waveform arrays from a list of raw events. Incomplete events are dropped if
        skip_incomplete_events (boards in allow_missing_boards may be missing). '''
        nevents = len(raw_events)
        event_arr = np.zeros(nevents, dtype=self.event_dtype)
        wvfm_arr = np.zeros(nevents, dtype=self.wvfm_dtype)
        keep = np.ones(nevents, dtype=bool)
        for ievent,events in enumerate(raw_events):
            if not events:
                keep[ievent] = False
                continue
            event = events['event']
            self.n_events_read += 1
            # boards with data in this event: an empty device block (payload <= 20 B) is returned as None (its serial
            # number is then unknown), a board that sent nothing has no device block at all
            board_index = {int(dev['serial'][0]): i for i, dev in enumerate(events['device'])
                           if dev is not None and events['data'][i] is not None and events['time'][i] is not None}
            missing = [iadc for iadc, sn in enumerate(self.sn_table) if sn not in board_index]
            self.n_events_board_missing[missing] += 1
            if self.skip_incomplete_events and any(self.sn_table[iadc] not in self.allow_missing_boards
                                                   for iadc in missing):
                keep[ievent] = False
                self.n_events_skipped += 1
                if self.n_events_skipped <= self.max_skip_warnings:
                    logging.warning(f'{self.classname}: skipped raw event {event["event"][0]}, missing boards '
                                    f'{[hex(self.sn_table[iadc]) for iadc in missing]}'
                                    + (' (further skipped events are only counted)'
                                       if self.n_events_skipped == self.max_skip_warnings else ''))
                continue
            event_arr[ievent]['event'] = event['event'][0]
            event_arr[ievent]['n_dev'] = event['n_dev'][0]
            for iadc, sn in enumerate(self.sn_table):
                if sn not in board_index:
                    continue
                i = board_index[sn]
                data = events['data'][i]
                time = events['time'][i]
                channels = data['channel']
                # channel mask: first event with this board is the reference, count the events that differ
                bit_mask = np.uint64(time['bit_mask'][0])
                if self.channel_mask[iadc] == 0:
                    self.channel_mask[iadc] = bit_mask
                elif bit_mask != self.channel_mask[iadc]:
                    self.n_events_channel_mask_changed[iadc] += 1
                event_arr[ievent]['sn'][iadc] = sn
                event_arr[ievent]['utime_ms'][iadc] = event['unix_ms'][0]
                # integer arithmetic: tai_s * 1e9 in float64 is rounded to 256 ns steps at ~1.8e18 ns
                event_arr[ievent]['tai_ns'][iadc] = (np.uint64(time['tai_s'][0]) * np.uint64(1_000_000_000)
                                                     + np.uint64(time['tai_ns'][0]))
                event_arr[ievent]['time_flag'][iadc] = time['flag'][0]
                event_arr[ievent]['wvfm_valid'][iadc, channels] = True
                voltage = data['voltage']
                # Check for corrupted channels (2-bit word shift: samples not multiples of 4) and repair
                corrupted = np.any(voltage % 4 != 0, axis=-1)
                wvfm_arr[ievent]['corrupted'][iadc, channels] = corrupted
                if self.repair_corrupted and corrupted.any():
                    voltage = voltage.copy()
                    voltage[corrupted] = self.repair_shifted_words(voltage[corrupted])
                    wvfm_arr[ievent]['repaired'][iadc, channels] = corrupted
                # try/except instead of a length check: no cost unless the lengths differ
                try:
                    wvfm_arr[ievent]['samples'][iadc, channels] = voltage
                except ValueError as err:
                    raise ValueError(f'{self.classname}: board {hex(sn)} (ADC {iadc}) has waveforms of '
                                     f'{voltage.shape[-1]} samples in raw event {event["event"][0]}, expected '
                                     f'{self.n_samples} (from the first board with data in the file). Boards with '
                                     f'different waveform lengths are not supported ({self.input_filename}).') from err
                # Check for clipping (ADC saturation at max value ~32764), after the repair
                wvfm_arr[ievent]['clipped'][iadc, channels] = np.any(np.abs(voltage) >= 32764, axis=-1)

        event_arr = event_arr[keep]
        wvfm_arr = wvfm_arr[keep]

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
        return event_arr[mask], wvfm_arr[mask]

    def next(self):
        event_arr = np.empty((0,), dtype=self.event_dtype)
        wvfm_arr = np.empty((0,), dtype=self.wvfm_dtype)
        if self.rank == 0 and self.file_has_events:
            # only read from single process. Read batches until at least one event is kept or the data end: a batch
            # in which every event was skipped must not end the loop (h5flow stops at the first empty slice)
            while True:
                n_request = (self.batch_size if self.end_position is None
                             else min(self.batch_size, self.end_position - self.curr_position))
                raw_events = self._read_raw_events(n_request) if n_request > 0 else []
                self.curr_position += len(raw_events)
                if raw_events:
                    event_arr, wvfm_arr = self._build_events(raw_events)
                # abort only if this batch kept nothing either (n_events_written is updated after the loop)
                if (self.n_events_written == 0 and len(event_arr) == 0
                        and self.n_events_skipped >= self.abort_if_first_n_skipped):
                    raise RuntimeError(f'first {self.n_events_skipped} events all skipped\n'
                                       + self._missing_board_message())
                if len(event_arr) or not raw_events:
                    break
            if not raw_events and self.n_events_written == 0 and self.n_events_skipped > 0:
                raise RuntimeError('no event written\n' + self._missing_board_message())
            self.n_events_written += len(event_arr)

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
