//
//  SolarInferenceManager.swift
//  
//
//  Created by Sruthi Manoj on 5/30/26.
//


import Vision
import CoreML
import SwiftUI

class SolarInferenceManager {
    // Shared model instance
    private var model: VNCoreMLModel?

    init() {
        // Load the model
        if let config = try? MLModelConfiguration(),
           let coreModel = try? PVSoilingDetector(configuration: config).model {
            self.model = try? VNCoreMLModel(for: coreModel)
        }
    }

    func classify(image: UIImage, hour: Double, irradiance: Double, completion: @escaping (PowerLossResult?) -> Void) {
        // 1. Prepare Numerical Data
        let numData = try! MLMultiArray(shape: [1, 2], dataType: .float32)
        numData[0] = NSNumber(value: hour)
        numData[1] = NSNumber(value: irradiance)

        // 2. Resize Image to 224x224 (The model's required input size)
        guard let resizedImage = resizeImage(image: image, to: CGSize(width: 224, height: 224)),
              let pixelBuffer = buffer(from: resizedImage) else { return }

        // 3. Direct Prediction (Bypassing Vision for multi-input)
        do {
            let model = try PVSoilingDetector(configuration: .init())
            let output = try model.prediction(image: pixelBuffer, numerical_data: numData)
            
            let array = output.predictions
            
            completion(PowerLossResult(
                powerLossPercentage: array[1].doubleValue * 100,
                lowerBound: array[0].doubleValue * 100,
                upperBound: array[2].doubleValue * 100
            ))
        } catch {
            print("Inference error: \(error)")
            completion(nil)
        }
    }

    // Helper to resize UIImage
    func resizeImage(image: UIImage, to size: CGSize) -> UIImage? {
        UIGraphicsBeginImageContextWithOptions(size, false, 1.0)
        image.draw(in: CGRect(origin: .zero, size: size))
        let newImage = UIGraphicsGetImageFromCurrentImageContext()
        UIGraphicsEndImageContext()
        return newImage
    }

    // Helper to convert UIImage to CVPixelBuffer
    private func buffer(from image: UIImage) -> CVPixelBuffer? {
        let attrs = [kCVPixelBufferCGImageCompatibilityKey: kCFBooleanTrue,
                     kCVPixelBufferCGBitmapContextCompatibilityKey: kCFBooleanTrue] as CFDictionary
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, Int(image.size.width), Int(image.size.height), kCVPixelFormatType_32ARGB, attrs, &pixelBuffer)
        
        guard status == kCVReturnSuccess, let buffer = pixelBuffer else { return nil }
        
        CVPixelBufferLockBaseAddress(buffer, [])
        let data = CVPixelBufferGetBaseAddress(buffer)
        let rgbColorSpace = CGColorSpaceCreateDeviceRGB()
        let context = CGContext(data: data, width: Int(image.size.width), height: Int(image.size.height), bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer), space: rgbColorSpace, bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue)
        
        context?.draw(image.cgImage!, in: CGRect(x: 0, y: 0, width: image.size.width, height: image.size.height))
        CVPixelBufferUnlockBaseAddress(buffer, [])
        return buffer
    }
}
