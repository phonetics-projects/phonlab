''' In this __init__ stub we are incrementing the definition of __all__ with each import statement.  This is to 
make it easier to ensure that each imported function is added to __all__.

To add a new function to the package it should be listed here, and should be added to the documentation
by having a complete doc string and then added to one of the .rst files in the phonlab/docs/source directory.
'''

__all__ = []

from .acoustic.nasality_measures import nasality, nasalance
__all__ += ['nasality',
            'nasalance']

from .acoustic.choose_order_ import choose_order
__all__ += ["choose_order"]

from .acoustic.rlpc import RLPC_formants
__all__ += ["RLPC_formants"]

from .acoustic.tvlp import TVLP_formants, tvlp_warmup_numba
__all__ += ["TVLP_formants",
            "tvlp_warmup_numba"]

from .acoustic.display_wave_ import display_wave
__all__ += ["display_wave"]

from .acoustic.DPPT import DPPT_formants
__all__ += ["DPPT_formants"]

from .acoustic.amp_env import amplitude_envelope
__all__ += ["amplitude_envelope"]

from .acoustic.burst_detect import burst
__all__ += ["burst"]

from .acoustic.cepstral import compute_cepstrogram, CPP, cepstral_smooth
__all__ += ["compute_cepstrogram", 
            "CPP", "cepstral_smooth"]

from .acoustic.multitaper_ import compute_mt_sgram, tandem_spectrum
__all__ += ["compute_mt_sgram", "tandem_spectrum"]

from .acoustic.fric_meas import hz2bark, bark2hz, fricative, tandem_fric
__all__ += ["hz2bark", 
            "bark2hz", 
            "fricative",
            "tandem_fric"]

from .acoustic.gci import gci, gci_sedreams
__all__ += ["gci",
            "gci_sedreams"]

from .acoustic.get_HNR import HNR
__all__ += ["HNR"]

from .acoustic.get_f0_ import get_rms, get_f0, get_f0_srh, get_f0_acd
__all__ += ["get_rms", 
            "get_f0", 
            "get_f0_srh", 
            "get_f0_acd"]

from .acoustic.f0_range_ import get_f0_range
__all__ += ["get_f0_range"]

from .acoustic.median_f0_ import get_medianF0
__all__ += ["get_medianF0"]

from .acoustic.vad import VAD
__all__ += ["VAD"]

from .acoustic.shs import get_f0_shs
__all__ += ["get_f0_shs"]

from .acoustic.h2h1_ import h2h1
__all__ += ["h2h1"]

from .acoustic.lpc_residual import lpcresidual, overlap_add
__all__ += ["lpcresidual", 
            "overlap_add"]

from .acoustic.rhythm import get_rhythm_spectrum,rhythmogram
__all__ += ["get_rhythm_spectrum", 
            "rhythmogram"]

from .acoustic.sgram_ import sgram, compute_sgram, typed_sgram
__all__ += ["sgram", 
            "compute_sgram",
            "typed_sgram"]

from .acoustic.tidypraat import formant_to_df, pitch_to_df, intensity_to_df, mfcc_to_df
__all__ += ["formant_to_df", 
            "pitch_to_df", 
            "intensity_to_df", 
            "mfcc_to_df"]

from .acoustic.track_formants_ import track_formants
__all__ += ["track_formants"]

from .acoustic.choose_speaker_ import choose_speaker
__all__ += ["choose_speaker"]

from .acoustic.ifc_formant import IFC_formants, ifc_speaker_params, ifc_warmup_numba
__all__ += ["IFC_formants",
            "ifc_speaker_params",
            "ifc_warmup_numba"]

from .acoustic.lpc_formant import LPC_formants
__all__ += ["LPC_formants"]

from .acoustic.vowel_norm import get_deltaF, deltaF_norm, resize_vt
__all__ += ["get_deltaF", 
            "deltaF_norm", 
            "resize_vt"]

from .artic.egg2oq_ import egg_to_oq
__all__ += ["egg_to_oq"]

from .auditory.add_noise_ import peak_rms, add_noise
__all__ += ["peak_rms", 
            "add_noise"]

from .auditory.audspec import Audspec
__all__ += ["Audspec"]

from .auditory.mfcc_ import mfcc
__all__ += ["mfcc"]

from .auditory.mel_sgram import compute_mel_sgram, linear_to_mel_weight_matrix, mel_to_Hz, Hz_to_mel
__all__ += ["compute_mel_sgram", 
            "mel_to_Hz", 
            "Hz_to_mel", 
            "linear_to_mel_weight_matrix"]

from .auditory.noise_vocoder import shannon_bands, third_octave_bands, vocode, apply_filterbank
__all__ += ["shannon_bands", 
            "third_octave_bands", 
            "vocode", 
            "apply_filterbank"]

from .auditory.sigcor import sigcor_noise
__all__ += ["sigcor_noise"]

from .auditory.sinewave_synth import sine_synth
__all__ += ["sine_synth"]

from .utils.prep_audio_ import prep_audio
__all__ += ["prep_audio"]

from .utils.textgrid import tg_tiernames, read_textgrid_with
__all__ += ["tg_tiernames",
            "read_textgrid_with"]

from .utils.tidy import df_to_tg, tg_to_df, add_context, merge_tiers, adjust_boundaries, explode_intervals, interpolate_measures, srt_to_df, split_speaker_df
__all__ += ["df_to_tg", 
            "tg_to_df", 
            "add_context", 
            "merge_tiers", 
            "adjust_boundaries", 
            "explode_intervals", 
            "interpolate_measures", 
            "srt_to_df", 
            "split_speaker_df"]

from .utils.align_series import align_timeseries
__all__ += ["align_timeseries"]

from .utils.voicing import add_voicing_info
__all__ += ["add_voicing_info"]

from .utils.signal import loadsig, channels_are_duplicates
__all__ += ["loadsig",
            "channels_are_duplicates"]

from .utils.plot_tiers import plot_tier, make_figure
__all__ += ["plot_tier", 
            "make_figure"]

from .utils.test_sig import test_signal
__all__ += ["test_signal"]

from .third_party.robustsmoothing import smoothn
__all__ += ["smoothn"]

from .utils.smooth1d_ import smooth1d
__all__ += ["smooth1d"]

from .utils.nonzero_groups import nonzero_groups
__all__ += ["nonzero_groups"]


