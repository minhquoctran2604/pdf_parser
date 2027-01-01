<!-- PAGE 1 -->

# ESP32 Series Datasheet Version 5.3

### 2.4 GHz Wi-Fi + Bluetooth® + Bluetooth LE SoC

Including:

ESP32-D0WD-V3 ESP32-U4WDH ESP32-S0WD – Not Recommended for New Designs (NRND) ESP32-D0WD – Not Recommended for New Designs (NRND) ESP32-D0WDQ6 – Not Recommended for New Designs (NRND) ESP32-D0WDQ6-V3 – Not Recommended for New Designs (NRND) ESP32-D0WDR2-V3 – End of Life (EOL), upgraded to ESP32-D0WDRH2-V3 www.espressif.com

<!-- PAGE 2 -->

| 4.2.2 | RTC Clock | 29 |
|---|---|---|

| 4.2.3 | Audio PLL Clock | 30 |
|---|---|---|

| 4.3 | RTC and Low-power Management |  | 30 |
|---|---|---|---|
|  | 4.3.1 | Power Management Unit (PMU) | 30 |
|  | 4.3.2 | Ultra-Low-Power Coprocessor | 31 |
| 4.4 | Timers and Watchdogs |  | 31 |
|  | 4.4.1 | General Purpose Timers | 31 |
|  | 4.4.2 | Watchdog Timers | 31 |
| 4.5 | Cryptographic Hardware Accelerators |  | 32 |
| 4.6 | Radio and Wi-Fi |  | 32 |
|  | 4.6.1 | 2.4 GHz Receiver | 32 |
|  | 4.6.2 | 2.4 GHz Transmitter | 33 |
|  | 4.6.3 | Clock Generator | 33 |
|  | 4.6.4 | Wi-Fi Radio and Baseband | 33 |
|  | 4.6.5 | Wi-Fi MAC | 34 |
| 4.7 | Bluetooth |  | 34 |
|  | 4.7.1 | Bluetooth Radio and Baseband | 34 |
|  | 4.7.2 | Bluetooth Interface | 34 |
|  | 4.7.3 | Bluetooth Stack | 35 |
|  | 4.7.4 | Bluetooth Link Controller | 35 |
| 4.8 | Digital Peripherals |  | 36 |
|  | 4.8.1 | General Purpose Input / Output Interface (GPIO) | 36 |
|  | 4.8.2 | Serial Peripheral Interface (SPI) | 36 |
|  | 4.8.3 | Universal Asynchronous Receiver Transmitter (UART) | 36 |
|  | 4.8.4 | I2C Interface | 37 |
|  | 4.8.5 | I2S Interface | 38 |
|  | 4.8.6 | Remote Control Peripheral | 38 |
|  | 4.8.7 | Pulse Counter Controller (PCNT) | 38 |
|  | 4.8.8 | LED PWM Controller | 39 |
|  | 4.8.9 | Motor Control PWM | 39 |
|  | 4.8.10 | SD/SDIO/MMC Host Controller | 40 |
|  | 4.8.11 | SDIO/SPI Slave Controller | 41 |
|  | 4.8.12 | TWAI® Controller | 42 |
|  | 4.8.13 | Ethernet MAC Interface | 42 |
| 4.9 | Analog Peripherals |  | 43 |
|  | 4.9.1 | Analog-to-Digital Converter (ADC) | 43 |
|  | 4.9.2 | Digital-to-Analog Converter (DAC) | 44 |
|  | 4.9.3 | Touch Sensor | 44 |
| 4.10 | Peripheral Pin Configurations |  | 46 |
| 5 | Electrical Characteristics |  | 51 |
| 5.1 | Absolute Maximum Ratings |  | 51 |
| 5.2 | Recommended Power Supply Characteristics |  | 51 |
| 5.3 | DC Characteristics (3.3 V, 25 °C) |  | 52 |
| 5.4 | RF Current Consumption in Active Mode |  | 52 |
| 5.5 | Reliability |  | 53 |

<!-- PAGE 3 -->

| 5.6 Wi-Fi Radio | 53 |
|---|---|
| 5.7 Bluetooth Radio | 54 |
| 5.7.1 Receiver –Basic Data Rate | 54 |
| 5.7.2 Transmitter –Basic Data Rate | 54 |
| 5.7.3 Receiver –Enhanced Data Rate | 55 |
| 5.7.4 Transmitter –Enhanced Data Rate | 55 |
| 5.8 Bluetooth LE Radio | 56 |
| 5.8.1 Receiver | 56 |
| 5.8.2 Transmitter | 58 |
| 6 Packaging | 59 |
| Related Documentation and Resources | 60 |
| Appendix A –ESP32 Pin Lists | 61 |
| A.1. Notes on ESP32 Pin Lists | 61 |
| A.2. GPIO_Matrix | 63 |
| A.3. Ethernet_MAC | 68 |
| A.4. IO_MUX | 68 |
| Revision History | 70 |

<!-- PAGE 4 -->

## List of Tables

| 1-1 ESP32 Series Comparison | 11 |
|---|---|
| 2-1 Pin Overview | 14 |
| 2-2 Analog Pins | 17 |
| 2-3 Power Pins | 18 |
| 2-4 Description of Timing Parameters for Power-up and Reset | 19 |
| 2-5 Pin-to-Pin Mapping Between Chip and In-Package Flash/PSRAM | 20 |
| 2-6 Pin-to-Pin Mapping Between Chip and Off-Package Flash/PSRAM | 20 |
| 3-1 Default Configuration of Strapping Pins | 22 |
| 3-2 Description of Timing Parameters for the Strapping Pins | 23 |
| 3-3 Chip Boot Mode Control | 23 |
| 3-4 U0TXD Printing Control | 25 |
| 3-5 Timing Control of SDIO Slave | 25 |
| 4-1 Memory and Peripheral Mapping | 28 |
| 4-2 Power Consumption by Power Modes | 30 |
| 4-3 ADC Characteristics | 43 |
| 4-4 ADC Calibration Results | 44 |
| 4-5 Capacitive-Sensing GPIOs Available on ESP32 | 45 |
| 4-6 Peripheral Pin Configurations | 46 |
| 5-1 Absolute Maximum Ratings | 51 |
| 5-2 Recommended Power Supply Characteristics | 51 |
| 5-3 DC Characteristics (3.3 V, 25 °C) | 52 |
| 5-4 Current Consumption Depending on RF Modes | 52 |
| 5-5 Reliability Qualifications | 53 |
| 5-6 Wi-Fi Radio Characteristics | 53 |
| 5-7 Receiver Characteristics –Basic Data Rate | 54 |
| 5-8 Transmitter Characteristics –Basic Data Rate | 54 |
| 5-9 Receiver Characteristics –Enhanced Data Rate | 55 |
| 5-10 Transmitter Characteristics –Enhanced Data Rate | 56 |
| 5-11 Receiver Characteristics –Bluetooth LE | 56 |
| 5-12 Transmitter Characteristics –Bluetooth LE | 58 |
| 6-1 Notes on ESP32 Pin Lists | 61 |
| 6-2 GPIO_Matrix | 63 |
| 6-3 Ethernet_MAC | 68 |

<!-- PAGE 5 -->

- EspressifSystems14

SubmitDocumentationFeedback

### 2.2 Pin Overview

Table 2-1. Pin Overview

| Name Analog | No. | Type | Function |  |
|---|---|---|---|---|
| VDDA | 1 | P | Analog power supply (2.3 V ∼3.6 V) |  |
| LNA_IN | 2 | I/O | RF input and output |  |
| VDD3P3 | 3 | P | Analog power supply (2.3 V ∼3.6 V) |  |
| VDD3P3 | 4 | P | Analog power supply (2.3 V ∼3.6 V) |  |
| VDD3P3_RTC |  |  |  |  |
| SENSOR_VP | 5 | I | GPIO36, | ADC1_CH0, RTC_GPIO0 |
| SENSOR_CAPP | 6 | I | GPIO37, | ADC1_CH1, RTC_GPIO1 |
| SENSOR_CAPN | 7 | I | GPIO38, | ADC1_CH2, RTC_GPIO2 |
| SENSOR_VN | 8 | I | GPIO39, | ADC1_CH3, RTC_GPIO3 |
| CHIP_PU | 9 | I | High: On; enables the chip Low: Off; the chip shuts down Note: Do not leave the CHIP_PU pin fol ating. |  |
| VDET_1 | 10 | I | GPIO34, | ADC1_CH6, RTC_GPIO4 |
| VDET_2 | 11 | I | GPIO35, | ADC1_CH7, RTC_GPIO5 |
| 32K_XP | 12 | I/O | GPIO32, ADC1_CH4, RTC_GPIO9, TOUCH9, 32K_XP (32.768 kHz crystal oscillator input) |  |
| 32K_XN | 13 | I/O | GPIO33, ADC1_CH5, RTC_GPIO8, TOUCH8, 32K_XN (32.768 kHz crystal oscillator output) |  |
| GPIO25 | 14 | I/O | GPIO25, ADC2_CH8, RTC_GPIO6, DAC_1, EMAC_RXD0 |  |
| GPIO26 | 15 | I/O | GPIO26, ADC2_CH9, RTC_GPIO7, DAC_2, EMAC_RXD1 |  |
| GPIO27 | 16 | I/O | GPIO27, ADC2_CH7, RTC_GPIO17, TOUCH7, EMAC_RX_DV |  |
| MTMS | 17 | I/O | GPIO14, ADC2_CH6, RTC_GPIO16, TOUCH6, EMAC_TXD2, HSPICLK, HS2_CLK, SD_CLK, | MTMS |
| MTDI | 18 | I/O | GPIO12, ADC2_CH5, RTC_GPIO15, TOUCH5, EMAC_TXD3, HSPIQ, HS2_DATA2, SD_DATA2, | MTDI |
| VDD3P3_RTC | 19 | P | Input power supply for RTC IO (2.3 V ∼3.6 V) |  |
| MTCK | 20 | I/O | GPIO13, ADC2_CH4, RTC_GPIO14, TOUCH4, EMAC_RX_ER, HSPID, HS2_DATA3, SD_DATA3, | MTCK |
| MTDO | 21 | I/O | GPIO15, ADC2_CH3, RTC_GPIO13, TOUCH3, EMAC_RXD3, HSPICS0, HS2_CMD, SD_CMD, | MTDO |

<!-- PAGE 6 -->

- EspressifSystems15

SubmitDocumentationFeedback

| Name | No. | Type | Function |  |  |  |
|---|---|---|---|---|---|---|
| GPIO2 | 22 | I/O | GPIO2, | ADC2_CH2, RTC_GPIO12, TOUCH2, HSPIWP, HS2_DATA0, SD_DATA0 |  |  |
| GPIO0 | 23 | I/O | GPIO0, | ADC2_CH1, RTC_GPIO11, TOUCH1, EMAC_TX_CLK, CLK_OUT1, |  |  |
| GPIO4 | 24 | I/O | GPIO4, ADC2_CH0, RTC_GPIO10, TOUCH0, EMAC_TX_ER, HSPIHD, HS2_DATA1, SD_DATA1 |  |  |  |
| VDD_SDIO |  |  |  |  |  |  |
| GPIO16 | 25 | I/O | GPIO16, | HS1_DATA4, U2RXD, EMAC_CLK_OUT |  |  |
| VDD_SDIO | 26 | P | Output power supply: 1.8 V or the same voltage as VDD3P3_RTC |  |  |  |
| GPIO17 | 27 | I/O | GPIO17, | HS1_DATA5, U2TXD, EMAC_CLK_OUT_180 |  |  |
| SD_DATA_2 | 28 | I/O | GPIO9, HS1_DATA2, U1RXD, |  | SD_DATA2, | SPIHD |
| SD_DATA_3 | 29 | I/O | GPIO10, HS1_DATA3, U1TXD, |  | SD_DATA3, | SPIWP |
| SD_CMD | 30 | I/O | GPIO11, HS1_CMD, U1RTS, |  | SD_CMD, | SPICS0 |
| SD_CLK | 31 | I/O | GPIO6, HS1_CLK, U1CTS, |  | SD_CLK, | SPICLK |
| SD_DATA_0 | 32 | I/O | GPIO7, HS1_DATA0, U2RTS, |  | SD_DATA0, | SPIQ |
| SD_DATA_1 | 33 | I/O | GPIO8, HS1_DATA1, U2CTS, |  | SD_DATA1, | SPID |
| VDD3P3_CPU |  |  |  |  |  |  |
| GPIO5 | 34 | I/O | GPIO5, | HS1_DATA6, VSPICS0, EMAC_RX_CLK |  |  |
| GPIO18 | 35 | I/O | GPIO18, HS1_DATA7, VSPICLK |  |  |  |
| GPIO23 | 36 | I/O | GPIO23, HS1_STROBE, VSPID |  |  |  |
| VDD3P3_CPU | 37 | P | Input power supply for CPU IO (1.8 V ∼3.6 V) |  |  |  |
| GPIO19 | 38 | I/O | GPIO19, U0CTS, VSPIQ, EMAC_TXD0 |  |  |  |
| GPIO22 | 39 | I/O | GPIO22, U0RTS, VSPIWP, EMAC_TXD1 |  |  |  |
| U0RXD | 40 | I/O | GPIO3, | U0RXD, | CLK_OUT2 |  |
| U0TXD | 41 | I/O | GPIO1, | U0TXD, | CLK_OUT3, EMAC_RXD2 |  |
| GPIO21 | 42 | I/O | GPIO21, VSPIHD, EMAC_TX_EN |  |  |  |
| Analog |  |  |  |  |  |  |
| VDDA | 43 | P | Analog power supply (2.3 V ∼3.6 V) |  |  |  |
| XTAL_N | 44 | O | External crystal output |  |  |  |
| XTAL_P | 45 | I | External crystal input |  |  |  |
| VDDA | 46 | P | Analog power supply (2.3 V ∼3.6 V) |  |  |  |
| CAP2 | 47 | I | Connects to a 3.3 nF (10%) capacitor and 20 kΩresistor in parallel to CAP1 |  |  |  |

<!-- PAGE 7 -->

EspressifSystems16

SubmitDocumentationFeedback

1. Function names:

    CLK_OUT… clock output   SPICLK HSPICLK VSPICLK SPI clock signal  HS…_CLK SDIO Master clock signal SD_CLK SDIO Slave clock signal } EMAC clock signal EMAC_TX_CLK EMAC_RX_CLK } UART0/1/2 hardware flow control signals U…_RTS U…_CTS } UART0/1/2 receive/transmit signals MTMS U…_RXD U…_TXD   MTDI MTCK MTDO JTAG interface signals  GPIO… General-purpose input/output with signals routed via the GPIO matrix. For more details on the GPIO matrix, see ESP32 Technical Reference Manual > Chapter IO MUX and GPIO Matrix。
2. Regarding highlighted cells, see Section 2.3.1 Restrictions for GPIOs and RTC_GPIOs. ESP32SeriesDatasheetv5.3
3. For a quick reference guide to using the IO_MUX, Ethernet MAC, and GPIO Matrix pins of ESP32, please refer to Appendix

| Name | No. | Type | Function |
|---|---|---|---|
| CAP1 | 48 | I | Connects to a 10 nF series capacitor to ground |
| GND | 49 | P | Ground |

Notes for Table 2-1 Pin Overview:

<!-- PAGE 8 -->

### 2.3 IO Pins

#### 2.3.1 Restrictions for GPIOs and RTC_GPIOs

All IO pins of the ESP32 have GPIO and some have RTC_GPIO pin functions. However, these IO pins are multifunctional and can be configured for different purposes based on the requirements. Some IOs have restrictions for usage. It is essential to consider their multiplexed nature and the limitations when using these IO pins.

In Table 2-1 Pin Overview some pin functions are highlighted, specically:

- GPIO – Input only pins, output is not supported due to lack of pull-up/pull-down resistors.
- GPIO – allocated for communication with in-package flash/PSRAM and NOT recommended for other uses. For details, see Section 2.6 Pin Mapping Between Chip and Flash/PSRAM.
- GPIO – have one of the following important functions:

    - Strapping pins – need to be at certain logic levels at startup. See Section 3 Boot Configurations.
    - JTAG interface – often used for debugging.
    - UART interface – often used for debugging.

See also Appendix A.1 – Notes on ESP32 Pin Lists.

### 2.4 Analog Pins

Table 2-2. Analog Pins

| Pin No. | Pin Name | Pin Type | Pin Function |
|---|---|---|---|
| 2 | LNA_IN | I/O | Low Noise Amplifier (LNA) input signal, Power Amplifier (PA) output signal |
| 9 | CHIP_PU | I | High: on, enables the chip (Powered up). Low: off, the chip powers off (powered down). Note: Do not leave the CHIP_PU pin floating. |
| 44 | XTAL_N | — | External clock input/output connected to chip’s crystal or oscillator. P/N means differential clock positive/negative. |
| 45 | XTAL_P | — |  |

### 2.5 Power Supply

#### 2.5.1 Power Pins ESP32’s digital pins are divided into three different power domains:

- VDD3P3_RTC
- VDD3P3_CPU
- VDD_SDIO

<!-- PAGE 9 -->

Table 2-3. Power Pins

| Pin No. | Pin Name | Direction | Power Supply |
|---|---|---|---|

Power Domain / Other|IO Pins|

| 1 | VDDA | Input | Analog power domain |  |
|---|---|---|---|---|
| 3 | VDD3P3 | Input | Analog power domain |  |
| 4 | VDD3P3 | Input | Analog power domain |  |
| 19 | VDD3P3_RTC1 | Input | RTC and part of Digital power domains | RTC IO |
| 26 | VDD3P3_SDIO2 | Input/Output | Analog power domain |  |
| 37 | VDD3P3_CPU3 | Input | Digital power domain | Digital IO |
| 43 | VDDA | Input | Analog power domain |  |
| 46 | VDDA | Input | Analog power domain |  |
| 49 | GND | – | External ground connection |  |

- 1 VDD3P3_RTC is also the input power supply for RTC and CPU.
- 2 VDD_SDIO connects to the output of an internal LDO whose input is VDD3P3_RTC. When VDD_SDIO is connected to the same PCB net together with VDD3P3_RTC, the internal LDO is disabled automatically.
- 3 VDD3P3_CPU is also the input power supply for CPU.

#### 2.5.2 Power Scheme The power scheme is shown in Figure 2-3 ESP32 Power Scheme.

VDD3P3_RTC VDD3P3_CPU

R = 6 Ω

1.8 V LDO LDO 1.1 V LDO 1.1 V

VDD_SDIO 3.3 V/1.8 V

SDIO

RTC

CPU

Domain

Domain

Domain

Figure 2-3. ESP32 Power Scheme

<!-- PAGE 10 -->

The internal LDO can be configured as having 1.8 V, or the same voltage as VDD3P3_RTC. It can be powered off via software to minimize the current of flash/SRAM during the Deep-sleep mode.

#### 2.5.3 Chip Power-up and Reset

Once the power is supplied to the chip, its power rails need a short time to stabilize. After that, CHIP_PU – the pin used for power-up and reset – is pulled high to activate the chip. For information on CHIP_PU as well as power-up and reset timing, see Figure 2-4 and Table 2-4.

tSTBL tRST

VDD3P3_RTC Min

VDD

CHIP_PU

VIL_nRST

Figure 2-4. Visualization of Timing Parameters for Power-up and Reset

Table 2-4. Description of Timing Parameters for Power-up and Reset

| Parameter | Description | Min (µs) |
|---|---|---|
| tSTBL | Time reserved for the 3.3 V rails to stabilize before the CHIP_PU pin is pulled high to activate the chip | 50 |
| tRST | Time reserved for CHIP_PU to stay below VIL_nRST to reset the chip (see Table 5-3) | 50 |

- In scenarios where ESP32 is powered up and down repeatedly by switching the power rails, while there is a large capacitor on the VDD33 rail and CHIP_PU and VDD33 are connected, simply switching off the CHIP_PU power rail and immediately switching it back on may cause an incomplete power discharge cycle and failure to reset the chip adequately.

    An additional discharge circuit may be required to accelerate the discharge of the large capacitor on rail VDD33, which will ensure proper power-on-reset when the ESP32 is powered up again.
- When a battery is used as the power supply for the ESP32 series of chips and modules, a supply voltage supervisor is recommended, so that a boot failure due to low voltage is avoided. Users are recommended to pull CHIP_PU low if the power supply for ESP32 is below 2.3 V.

Notes on power supply:

- The operating voltage of ESP32 ranges from 2.3 V to 3.6 V. When using a single-power supply, the recommended voltage of the power supply is 3.3 V, and its recommended output current is 500 mA or more.
- PSRAM and flash both are powered by VDD_SDIO. If the chip has an in-package flash, the voltage of VDD_SDIO is determined by the operating voltage of the in-package flash. If the chip also connects to an external PSRAM, the operating voltage of external PSRAM must match that of the in-package flash.

    This also applies if the chip has an in-package PSRAM but also connects to an external flash.

<!-- PAGE 11 -->

- When VDD_SDIO 1.8 V is used as the power supply for external flash/PSRAM, a 2 kΩ grounding resistor should be added to VDD_SDIO. For the circuit design, please refer to ESP32 Hardware Design Guidelines.
- When the three digital power supplies are used to drive peripherals, e.g., 3.3 V flash, they should comply with the peripherals’ specifications.

### 2.6 Pin Mapping Between Chip and Flash/PSRAM

Table 2-5 lists the pin-to-pin mapping between the chip and the in-package flash/PSRAM. The chip pins listed here are not recommended for other usage.

For the data port connection between ESP32 and off-package flash/PSRAM please refer to Table 2-6.

- Table 2-5. Pin-to-Pin Mapping Between Chip and In-Package Flash/PSRAM

| ESP32-U4WDH | In-Package Flash (4 MB) |
|---|---|
| SD_DATA_1 | IO0/DI |
| GPIO17 | IO1/DO |
| SD_DATA_0 | IO2/WP# |
| SD_CMD | IO3/HOLD# |
| SD_CLK | CLK |
| GPIO16 | CS# |
| GND | VSS |
| VDD_SDIO1 | VDD |
| ESP32-D0WDRH2-V3 | In-Package PSRAM (2 MB) |
| SD_DATA_1 | SIO0/SI |
| SD_DATA_0 | SIO1/SO |
| SD_DATA_3 | SIO2 |
| SD_DATA_2 | SIO3 |
| SD_CLK | SCLK |
| GPIO162 | CE# |
| GND | VSS |
| VDD_SDIO1 | VDD |

- Table 2-6. Pin-to-Pin Mapping Between Chip and Off-Package Flash/PSRAM

| Chip Pin | Off-Package Flash |
|---|---|
| SD_DATA_1/SPID | IO0/DI |
| SD_DATA_0/SPIQ | IO1/DO |
| SD_DATA_3/SPIWP | IO2/WP# |
| SD_DATA_2/SPIHD | IO3/HOLD# |
| SD_CLK | CLK |
| SD_CMD | CS# |
| GND | VSS |
| VDD_SDIO | VDD |

Cont’d on next page

<!-- PAGE 12 -->

Table 2-6 – cont’d from previous page

| Chip Pin | Off-Package PSRAM |
|---|---|
| Chip Pin | Off-Package PSRAM |
| SD_DATA_1 | SIO0/SI |
| SD_DATA_0 | SIO1/SO |
| SD_DATA_3 | SIO2 |
| SD_DATA_2 | SIO3 |
| SD_CLK/GPIO173 | SCLK |
| GPIO162 | CE# |
| GND | VSS |
| VDD_SDIO | VDD |

VDD_SDIO must be powered by VDD3P3_RTC via a 6 Ω resistor. See Figure 2-3 ESP32 Power Scheme. 2. If GPIO16 is used to connect to PSRAM’s CE# signal, please add a pull-up resistor at the GPIO16 pin. See
ESP32-WROVER-E Datasheet > Figure Schematics of ESP32-WROVER-E. 3. SD_CLK and GPIO17 pins are available to connect to the SCLK signal of external PSRAM. • If SD_CLK pin is selected, one GPIO (i.e., GPIO17) will be saved. The saved GPIO can be used for other
purposes. This connection has passed internal tests, but relevant certification has not been completed. • Or GPIO17 pin is used to connect to the SCLK signal. This connection has passed relevant certification,
see certificates for ESP32-WROVER-E. Please select the proper pin for your specific applications.

<!-- PAGE 13 -->

## 3 Boot Configurations

The chip allows for configuring the following boot parameters through strapping pins and eFuse bits at power-up or a hardware reset, without microcontroller interaction.

- Chip boot mode

– Strapping pin: GPIO0 and GPIO2

- Internal LDO (VDD_SDIO) Voltage
    - Strapping pin: MTDI
    - eFuse bit: EFUSE_SDIO_FORCE and EFUSE_SDIO_TIEH

- U0TXD printing

– Strapping pin: MTDO

- Timing of SDIO Slave

– Strapping pin: MTDO and GPIO5

- JTAG signal source

– eFuse bit: EFUSE_DISABLE_JTAG

The default values of all the above eFuse bits are 0, which means that they are not burnt. Given that eFuse is one-time programmable, once an eFuse bit is programmed to 1, it can never be reverted to 0. For how to program eFuse bits, please refer to ESP32 Technical Reference Manual > Chapter eFuse Controller.

The default values of the strapping pins, namely the logic levels, are determined by pins’internal weak pull-up/pull-down resistors at reset if the pins are not connected to any circuit, or connected to an external high-impedance circuit.

Table 3-1. Default Configuration of Strapping Pins

| Strapping Pin | Default Configuration | Bit Value |
|---|---|---|
| GPIO0 | Pull-up | 1 |
| GPIO2 | Pull-down | 0 |
| MTDI | Pull-down | 0 |
| MTDO | Pull-up | 1 |
| GPIO5 | Pull-up | 1 |

To change the bit values, the strapping pins should be connected to external pull-down/pull-up resistances. If the ESP32 is used as a device by a host MCU, the strapping pin voltage levels can also be controlled by the host MCU.

All strapping pins have latches. At system reset, the latches sample the bit values of their respective strapping pins and store them until the chip is powered down or shut down. The states of latches cannot be changed in any other way. It makes the strapping pin values available during the entire chip operation, and the pins are freed up to be used as regular IO pins after reset.

The timing of signals connected to the strapping pins should adhere to the setup time and hold time specifications in Table 3-2 and Figure 3-1.
