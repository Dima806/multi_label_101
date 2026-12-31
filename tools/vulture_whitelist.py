# Vulture whitelist: names vulture reports as unused that are used for real.
# Hand-checked, as CLAUDE.md requires. Each entry is referenced below so vulture
# (run as `vulture src app tools/vulture_whitelist.py`) treats it as live.
#
# Two legitimate reasons a name lands here:
#   1. pydantic / pydantic-settings framework hooks that the library calls for us.
#   2. public plotting / model API exercised by the notebooks (which vulture does
#      not scan) rather than by src/ or app/.
#
# This file is never imported or executed; it exists only for vulture's static scan.

# --- pydantic / pydantic-settings hooks (called by the framework) ---
model_config  # Settings.model_config, read by pydantic
cls  # settings_customise_sources classmethod receiver
env_settings  # pydantic settings source argument
dotenv_settings  # pydantic settings source argument
file_secret_settings  # pydantic settings source argument
_.settings_customise_sources  # pydantic-settings source ordering hook
_._check_consistency  # pydantic model_validator, called on construction

# --- public API used by the notebooks, not by src/ or app/ ---
_.n_label_sets  # LabelPowerset explosion counter, shown in notebook 03
save_fig  # outputs/figures PNG writer, used by every notebook
save_json  # outputs/data JSON writer, used by every notebook
label_frequency_bars  # notebook 01 imbalance figure
cardinality_comparison_bars  # notebooks 01 and 02 one-winner figure
per_label_f1_bars  # notebooks 02, 04, 05 per-label figure
micro_macro_bars  # notebook 04 divergence figure
