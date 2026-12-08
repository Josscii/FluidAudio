#if TTS
import Foundation

/// Builds word-level timestamps from synthesized Kokoro chunks, frontend
/// phoneme spans, and original-vs-normalized text alignment.
enum KokoroAneWordTimestampBuilder {

    struct RenderedChunk {
        let part: KokoroAneSynthesisResult
        let scalarRange: Range<Int>
    }

    static func build(
        originalText: String,
        normalizedText: String?,
        phonemes: String,
        wordSpans: [KokoroAneWordPhonemeSpan],
        renderedChunks: [RenderedChunk],
        vocab: KokoroAneVocab
    ) -> [KokoroAneWordTimestamp] {
        guard !wordSpans.isEmpty, !renderedChunks.isEmpty else { return [] }

        let scalars = Array(phonemes.unicodeScalars)
        var scalarTimes = [(start: TimeInterval, end: TimeInterval)?](repeating: nil, count: scalars.count)
        var cumulativeTime: TimeInterval = 0

        for chunk in renderedChunks {
            let part = chunk.part
            guard part.acousticFrames > 0, part.sampleRate > 0 else {
                cumulativeTime += part.durationSeconds
                continue
            }
            let frameDuration = part.durationSeconds / Double(part.acousticFrames)
            let durations = part.predictedDurations
            var frameCursor = Int(durations.first ?? 0)
            var durationIndex = 1

            for scalarIndex in chunk.scalarRange where scalarIndex < scalars.count {
                guard vocab.map[Character(scalars[scalarIndex])] != nil else { continue }
                guard durationIndex < durations.count - 1 else { break }
                let frames = Int(durations[durationIndex])
                durationIndex += 1
                let start = cumulativeTime + Double(frameCursor) * frameDuration
                let end = cumulativeTime + Double(frameCursor + frames) * frameDuration
                scalarTimes[scalarIndex] = (start, end)
                frameCursor += frames
            }

            cumulativeTime += part.durationSeconds
        }

        // Map each frontend word span to its time interval.
        var normalizedTimedSpans: [(location: Int, length: Int, startTime: TimeInterval, endTime: TimeInterval)] = []
        normalizedTimedSpans.reserveCapacity(wordSpans.count)

        for span in wordSpans {
            let lower = max(0, span.phonemeScalarRange.lowerBound)
            let upper = min(scalars.count, span.phonemeScalarRange.upperBound)
            guard lower < upper else { continue }

            var startTime: TimeInterval?
            var endTime: TimeInterval?
            for index in lower..<upper {
                if let time = scalarTimes[index] {
                    if startTime == nil { startTime = time.start }
                    endTime = time.end
                }
            }
            guard let start = startTime, let end = endTime else { continue }
            normalizedTimedSpans.append((span.utf16Location, span.utf16Length, start, end))
        }

        guard !normalizedTimedSpans.isEmpty else { return [] }

        let targetNormalized = normalizedText ?? originalText
        if targetNormalized == originalText {
            let nsText = originalText as NSString
            return normalizedTimedSpans.compactMap { item in
                guard item.location >= 0, item.location + item.length <= nsText.length else { return nil }
                let word = nsText.substring(with: NSRange(location: item.location, length: item.length))
                return KokoroAneWordTimestamp(
                    word: word,
                    utf16Location: item.location,
                    utf16Length: item.length,
                    startTime: item.startTime,
                    endTime: item.endTime
                )
            }
        }

        return alignToOriginal(
            originalText: originalText,
            normalizedText: targetNormalized,
            normalizedSpans: normalizedTimedSpans
        )
    }

    // MARK: - Normalized -> Original text alignment

    private struct TextToken {
        let text: String
        let lowercased: String
        let utf16Location: Int
        let utf16Length: Int
    }

    private static func alignToOriginal(
        originalText: String,
        normalizedText: String,
        normalizedSpans: [(location: Int, length: Int, startTime: TimeInterval, endTime: TimeInterval)]
    ) -> [KokoroAneWordTimestamp] {
        let origTokens = tokenize(originalText)
        let normTokens = tokenize(normalizedText)
        let nsOrig = originalText as NSString

        guard !origTokens.isEmpty, !normTokens.isEmpty else {
            return []
        }

        // Longest Common Subsequence over lowercased tokens to anchor unchanged words.
        let matches = lcsMatches(
            origTokens.map(\.lowercased),
            normTokens.map(\.lowercased)
        )

        // Build mapping: each normToken index -> original UTF-16 range (location, length).
        var normToOrigRange = [(location: Int, length: Int)?](repeating: nil, count: normTokens.count)

        var prevOrig = -1
        var prevNorm = -1
        let sentinels = matches + [(origTokens.count, normTokens.count)]

        for (origIdx, normIdx) in sentinels {
            if origIdx < origTokens.count && normIdx < normTokens.count {
                let ot = origTokens[origIdx]
                normToOrigRange[normIdx] = (ot.utf16Location, ot.utf16Length)
            }

            let origGapStart = prevOrig + 1
            let origGapEnd = origIdx
            let normGapStart = prevNorm + 1
            let normGapEnd = normIdx

            if normGapStart < normGapEnd && origGapStart < origGapEnd {
                let gapStartLoc = origTokens[origGapStart].utf16Location
                let lastOrig = origTokens[origGapEnd - 1]
                let gapEndLoc = lastOrig.utf16Location + lastOrig.utf16Length
                let gapRange = (gapStartLoc, max(0, gapEndLoc - gapStartLoc))
                for n in normGapStart..<normGapEnd {
                    normToOrigRange[n] = gapRange
                }
            }

            prevOrig = origIdx
            prevNorm = normIdx
        }

        // Map each timed span in normalizedText to its overlapping normToken(s), then to origRange.
        var results: [KokoroAneWordTimestamp] = []
        results.reserveCapacity(normalizedSpans.count)

        var normCursor = 0
        for span in normalizedSpans {
            let spanStart = span.location
            let spanEnd = span.location + span.length

            while normCursor < normTokens.count &&
                normTokens[normCursor].utf16Location + normTokens[normCursor].utf16Length <= spanStart
            {
                normCursor += 1
            }

            var matchedOrigStart: Int?
            var matchedOrigEnd: Int?

            var scan = normCursor
            while scan < normTokens.count && normTokens[scan].utf16Location < spanEnd {
                if let origRange = normToOrigRange[scan] {
                    matchedOrigStart = matchedOrigStart.map { min($0, origRange.location) } ?? origRange.location
                    let end = origRange.location + origRange.length
                    matchedOrigEnd = matchedOrigEnd.map { max($0, end) } ?? end
                }
                scan += 1
            }

            guard let origStart = matchedOrigStart,
                  let origEnd = matchedOrigEnd,
                  origStart >= 0,
                  origEnd <= nsOrig.length,
                  origEnd > origStart
            else {
                continue
            }

            let origLen = origEnd - origStart
            // Merge consecutive normalized words that collapsed onto the same original token (e.g. "$45").
            if let last = results.last, last.utf16Location == origStart, last.utf16Length == origLen {
                results[results.count - 1] = KokoroAneWordTimestamp(
                    word: last.word,
                    utf16Location: origStart,
                    utf16Length: origLen,
                    startTime: last.startTime,
                    endTime: max(last.endTime, span.endTime)
                )
            } else {
                let word = nsOrig.substring(with: NSRange(location: origStart, length: origLen))
                results.append(
                    KokoroAneWordTimestamp(
                        word: word,
                        utf16Location: origStart,
                        utf16Length: origLen,
                        startTime: span.startTime,
                        endTime: span.endTime
                    )
                )
            }
        }

        return results
    }

    private static func tokenize(_ text: String) -> [TextToken] {
        var tokens: [TextToken] = []
        var currentStart: Int?
        var currentEnd = 0
        var currentText = ""

        func flush() {
            guard let start = currentStart, !currentText.isEmpty else { return }
            tokens.append(
                TextToken(
                    text: currentText,
                    lowercased: currentText.lowercased(),
                    utf16Location: start,
                    utf16Length: currentEnd - start
                )
            )
            currentStart = nil
            currentText = ""
        }

        for index in text.indices {
            let ch = text[index]
            let utf16Start = index.utf16Offset(in: text)
            let utf16Len = ch.utf16.count
            if ch.isWhitespace {
                flush()
            } else if ch.isLetter || ch.isNumber || ch == "'" || ch == "’" || ch == "$" || ch == "%" {
                if currentStart == nil { currentStart = utf16Start }
                currentEnd = utf16Start + utf16Len
                currentText.append(ch)
            } else {
                flush()
            }
        }
        flush()
        return tokens
    }

    private static func lcsMatches(_ a: [String], _ b: [String]) -> [(Int, Int)] {
        let m = a.count
        let n = b.count
        guard m > 0, n > 0 else { return [] }
        // Guard against quadratic memory on huge paragraphs by chunking or falling back if needed.
        if m * n > 250_000 {
            return greedyMatches(a, b)
        }
        var dp = Array(repeating: Array(repeating: 0, count: n + 1), count: m + 1)
        for i in stride(from: m - 1, through: 0, by: -1) {
            for j in stride(from: n - 1, through: 0, by: -1) {
                if a[i] == b[j] {
                    dp[i][j] = dp[i + 1][j + 1] + 1
                } else {
                    dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
                }
            }
        }
        var result: [(Int, Int)] = []
        var i = 0
        var j = 0
        while i < m && j < n {
            if a[i] == b[j] {
                result.append((i, j))
                i += 1
                j += 1
            } else if dp[i + 1][j] >= dp[i][j + 1] {
                i += 1
            } else {
                j += 1
            }
        }
        return result
    }

    private static func greedyMatches(_ a: [String], _ b: [String]) -> [(Int, Int)] {
        var result: [(Int, Int)] = []
        var j = 0
        for (i, token) in a.enumerated() {
            if let match = b[j...].firstIndex(of: token) {
                result.append((i, match))
                j = match + 1
            }
        }
        return result
    }
}
#endif
