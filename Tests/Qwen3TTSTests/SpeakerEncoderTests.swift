import XCTest
import MLX
@testable import Qwen3TTS

final class SpeakerEncoderTests: XCTestCase {

    func testSpeakerEncoderLoadsPyTorchOrderConvWeights() throws {
        let encoder = SpeakerEncoder()
        let convWeight = MLXArray.zeros([512, 128, 5], type: Float.self)
        let convBias = MLXArray.zeros([512], type: Float.self)

        encoder.load(weights: [
            "speaker_encoder.blocks.0.conv.weight": convWeight,
            "speaker_encoder.blocks.0.conv.bias": convBias,
        ])

        let firstBlock = try XCTUnwrap(encoder.blocks[0] as? TimeDelayNetBlock)
        XCTAssertEqual(firstBlock.conv.weight.shape, [512, 5, 128])
    }

    func testSpeakerEncoderLoadsAlreadyNormalizedConvWeightsWithoutTransposing() throws {
        let encoder = SpeakerEncoder()
        let convWeight = MLXArray.zeros([512, 5, 128], type: Float.self)
        let convBias = MLXArray.zeros([512], type: Float.self)

        encoder.load(weights: [
            "speaker_encoder.blocks.0.conv.weight": convWeight,
            "speaker_encoder.blocks.0.conv.bias": convBias,
        ])

        let firstBlock = try XCTUnwrap(encoder.blocks[0] as? TimeDelayNetBlock)
        XCTAssertEqual(firstBlock.conv.weight.shape, [512, 5, 128])
    }
}
