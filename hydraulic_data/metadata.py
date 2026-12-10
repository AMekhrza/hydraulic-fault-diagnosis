from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
SOURCE_URL = (
    "https://archive.ics.uci.edu/static/public/447/"
    "condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems.zip"
)
N_CYCLES = 2205
DEVELOPMENT_END = 1767
CYCLE_SECONDS = 60
TARGET = "pump_leakage"
PROFILE_LEVELS = {
    "cooler_condition": (3, 20, 100),
    "valve_condition": (73, 80, 90, 100),
    TARGET: (0, 1, 2),
    "accumulator_pressure": (90, 100, 115, 130),
    "stability_flag": (0, 1),
}
FAULT_COLUMNS = tuple(PROFILE_LEVELS)[:4]
REGIME_COLUMNS = tuple(name for name in FAULT_COLUMNS if name != TARGET)
LEAKAGE_LABELS = {0: "Нет утечки", 1: "Слабая утечка", 2: "Сильная утечка"}


@dataclass(frozen=True)
class Channel:
    name: str
    quantity: str
    unit: str
    frequency_hz: int
    inputs: tuple[str, ...] = ()

    @property
    def samples_per_cycle(self) -> int:
        return self.frequency_hz * CYCLE_SECONDS

    @property
    def kind(self) -> str:
        return "virtual" if self.inputs else "physical"


CHANNELS = (
    *(Channel(f"PS{i}", "Давление", "бар", 100) for i in range(1, 7)),
    Channel("EPS1", "Электрическая мощность привода", "Вт", 100),
    *(Channel(f"FS{i}", "Объёмный расход", "л/мин", 10) for i in range(1, 3)),
    *(Channel(f"TS{i}", "Температура", "°C", 1) for i in range(1, 5)),
    Channel("VS1", "Виброскорость (среднеквадратичное значение)", "мм/с", 1),
    Channel("CE", "Эффективность охлаждения", "%", 1, ("TS3", "TS4", "ambient_temperature")),
    Channel("CP", "Мощность охлаждения", "кВт", 1, ("TS3", "TS4", "FS2")),
    Channel("SE", "КПД системы", "%", 1, ("PS2", "FS1", "EPS1")),
)
DATA_FILES = tuple(f"{channel.name}.txt" for channel in CHANNELS) + ("profile.txt",)
