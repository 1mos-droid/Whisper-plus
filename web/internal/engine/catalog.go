package engine

// Model is one speech recognition model the app offers.
type Model struct {
	ID          string `json:"id"`
	Name        string `json:"name"`
	Languages   string `json:"languages"`
	Summary     string `json:"summary"`
	Status      string `json:"status"` // tested | experimental
	Speed       string `json:"speed"`  // plain words, from the README's model notes
	WordTimes   bool   `json:"word_times"`
	Vocabulary  bool   `json:"vocabulary"`         // biased towards the glossary while decoding
	Download    string `json:"download,omitempty"` // whisperplus.downloads key, for "is it downloaded?"
	SizeMB      int    `json:"size_mb,omitempty"`
	Needs       string `json:"needs,omitempty"` // Python module that must be importable
	Recommended bool   `json:"recommended,omitempty"`
}

// Models in the order the picker shows them. Status and speed come from
// the project README's model table ("tested" = run end to end in CI or the
// benchmark; "experimental" = the code targets the library but hasn't run
// in a real session yet).
var Models = []Model{
	{ID: "parakeet-onnx", Name: "Parakeet TDT v2", Languages: "English",
		Summary: "Best all-rounder on a plain CPU. Word timings, confidence and glossary boosting.",
		Status:  "tested", Speed: "Fast on CPU", WordTimes: true, Vocabulary: true,
		Download: "parakeet-v2-int8", SizeMB: 650, Recommended: true},
	{ID: "parakeet-v3-onnx", Name: "Parakeet TDT v3", Languages: "25 European languages",
		Summary: "The same engine for French, German, Spanish and 22 more. Installs and loads in tests; accuracy not yet measured.",
		Status:  "experimental", Speed: "Fast on CPU", WordTimes: true, Vocabulary: true,
		Download: "parakeet-v3-int8", SizeMB: 670},
	{ID: "whisper-turbo-onnx", Name: "Whisper Turbo", Languages: "99 languages",
		Summary: "Faster Whisper on CPU. Text only: subtitle times are estimated.",
		Status:  "experimental", Speed: "Faster Whisper on CPU", WordTimes: false,
		Download: "whisper-turbo-int8", SizeMB: 1000},
	{ID: "whisper-large-v3-onnx", Name: "Whisper Large v3", Languages: "99 languages",
		Summary: "The baseline to beat. Slow on CPU, and text only: times are estimated.",
		Status:  "tested", Speed: "Slow on CPU", WordTimes: false,
		Download: "whisper-large-v3-int8", SizeMB: 1100},
	{ID: "whisper-large-v3", Name: "Whisper Large v3 (faster-whisper)", Languages: "99 languages",
		Summary: "GPU or CPU through faster-whisper, with word timings and your glossary as a prompt.",
		Status:  "experimental", Speed: "GPU or CPU", WordTimes: true, Vocabulary: true,
		Needs: "faster_whisper"},
	{ID: "qwen3-asr", Name: "Qwen3-ASR 1.7B", Languages: "Many languages",
		Summary: "Needs a GPU. Uses your glossary as context while decoding.",
		Status:  "experimental", Speed: "Needs a GPU", WordTimes: true, Vocabulary: true,
		Needs: "qwen_asr"},
}

// FindModel returns the catalogue entry for id.
func FindModel(id string) (Model, bool) {
	for _, m := range Models {
		if m.ID == id {
			return m, true
		}
	}
	return Model{}, false
}

// Languages offered for models that take a language hint ("" = detect).
var Languages = []struct {
	Code string `json:"code"`
	Name string `json:"name"`
}{
	{"en", "English"}, {"", "Detect automatically"}, {"fr", "French"}, {"de", "German"},
	{"es", "Spanish"}, {"pt", "Portuguese"}, {"it", "Italian"}, {"nl", "Dutch"},
	{"pl", "Polish"}, {"ru", "Russian"}, {"uk", "Ukrainian"}, {"sv", "Swedish"},
	{"zh", "Chinese"}, {"ja", "Japanese"}, {"ko", "Korean"}, {"ar", "Arabic"},
	{"hi", "Hindi"}, {"tr", "Turkish"},
}

// Formats the pipeline can write.
var Formats = []string{"txt", "srt", "vtt", "json"}
