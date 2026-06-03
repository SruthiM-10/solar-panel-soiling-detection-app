//
//  PowerLossResult.swift
//  
//
//  Created by Sruthi Manoj on 5/30/26.
//


import Foundation

struct PowerLossResult: Identifiable {
    let id = UUID()
    let powerLossPercentage: Double
    let lowerBound: Double
    let upperBound: Double
}