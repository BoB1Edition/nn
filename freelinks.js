{
    Neurons: [{
        id: "1",
        weight: [0,1,2],
        activation_function: "SigmoidFunction"
    },
    {
        id: "2",
        weight: [0,1,2],
        activation_function: "SigmoidFunction"
    }]
    Links: [
        { 
            in: 1,
            out: [2, 4, 8]
        },
        { 
            in: 2,
            out: [1, 8, 4]
        }
    ]
}