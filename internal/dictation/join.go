package dictation

import (
	"strings"
	"unicode/utf8"
)

// JoinSegments concatenates finalized transcript segments using conservative
// multilingual boundary rules:
//   - Preserves original text, punctuation, and existing boundary whitespace.
//   - Does not insert ASCII spaces between adjacent CJK characters.
//   - Inserts a single ASCII space only when joining two adjacent ASCII word
//     characters (letters or digits) that have no separating whitespace.
func JoinSegments(segments []string) string {
	var b strings.Builder
	hasPrev := false
	prevLastIsASCIIWord := false

	for _, seg := range segments {
		if seg == "" {
			continue
		}
		first, _ := utf8.DecodeRuneInString(seg)
		if hasPrev && prevLastIsASCIIWord && isASCIIWordRune(first) {
			b.WriteByte(' ')
		}
		b.WriteString(seg)
		last, _ := utf8.DecodeLastRuneInString(seg)
		prevLastIsASCIIWord = isASCIIWordRune(last)
		hasPrev = true
	}

	return b.String()
}

func isASCIIWordRune(r rune) bool {
	return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9')
}
