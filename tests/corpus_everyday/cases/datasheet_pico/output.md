<!-- PAGE 1 -->

**Raspberry Pi** | **Raspberry Pi Pico Datasheet** **Datasheet**

# Raspberry Pi Pico Datasheet An RP2040-based microcontroller board

Raspberry Pi Ltd

![Figure page 1](input_figure_p1.png)

<!-- PAGE 2 -->

## Colophon

©︎ 2022-2026 Raspberry Pi Ltd This documentation is licensed under a Creative Commons Attribution-NoDerivatives 4.0 International (CC BY-ND).

| Release | 22 |
|---|---|
| Build date | 19/11/2026 |
| Build version | d9d02bdfeecd |

Legal disclaimer notice

TECHNICAL AND RELIABILITY DATA FOR RASPBERRY PI PRODUCTS (INCLUDING DATASHEETS) AS MODIFIED FROM TIME TO TIME (“RESOURCES”) ARE PROVIDED BY RASPBERRY PI LTD (“RPL”) “AS IS” AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. TO THE MAXIMUM EXTENT PERMITTED BY APPLICABLE LAW IN NO EVENT SHALL RPL BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED

- TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THE RESOURCES, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

RPL reserves the right to make any enhancements, improvements, corrections or any other modifications to the RESOURCES or any products described in them at any time and without further notice.

The RESOURCES are intended for skilled users with suitable levels of design knowledge. Users are solely responsible for their selection and use of the RESOURCES and any application of the products described in them. User agrees to indemnify and hold RPL harmless against all liabilities, costs, damages or other losses arising out of their use of the RESOURCES.

RPL grants users permission to use the RESOURCES solely in conjunction with the Raspberry Pi products. All other use of the RESOURCES is prohibited. No licence is granted to any other RPL or other third party intellectual property right.

HIGH RISK ACTIVITIES. Raspberry Pi products are not designed, manufactured or intended for use in hazardous environments requiring fail safe performance, such as in the operation of nuclear facilities, aircraft navigation or communication systems, air traffic control, weapons systems or safety-critical applications (including life support systems and other medical devices), in which the failure of the products could lead directly to death, personal injury or severe physical or environmental damage (“High Risk Activities”). RPL specifically disclaims any express or implied warranty of fitness for High Risk Activities and accepts no liability for use or inclusions of Raspberry Pi products in High Risk Activities.

Raspberry Pi products are provided subject to RPL’s Standard Terms. RPL’s provision of the RESOURCES does not expand or otherwise modify RPL’s Standard Terms including but not limited to the disclaimers and warranties expressed in them.

Colophon 1

<!-- PAGE 3 -->

Table of Contents

1. About Raspberry Pi Pico......................................................................................................... 3 1.1. Raspberry Pi Pico design files............................................................................................. 5 2. Mechanical specification........................................................................................................ 6 2.1. Raspberry Pi Pico pinout.................................................................................................. 6
3. Electrical specification.......................................................................................................... 12 3.1. Power consumption..................................................................................................... 12 3.1.1. Popcorn........................................................................................................... 12 3.1.2. BOOTSEL mode................................................................................................... 15 3.1.3. DORMANT mode.................................................................................................. 16 3.1.4. SLEEP mode...................................................................................................... 17
4. Applications information....................................................................................................... 19

2.2. Surface-mount footprint................................................................................................... 8
2.3. Recommended operating conditions.................................................................................... 10

4.1. Programming the flash.................................................................................................. 19
4.2. General purpose I/O..................................................................................................... 19
4.3. Using the ADC............................................................................................................ 19
4.4. Powerchain.............................................................................................................. 20
4.5. Powering Pico............................................................................................................ 20
4.6. Using a battery charger.................................................................................................. 22
4.7. USB...................................................................................................................... 23
4.8. Debugging............................................................................................................... 23

Appendix A. Availability........................................................................................................... 24

  A.1. Support.................................................................................................................. 24
  A.2. Ordering code............................................................................................................ 24

  Appendix B. Pico schematic...................................................................................................... 25 Appendix C. Pico component locations........................................................................................... 26 Appendix D. Documentation Release History..................................................................................... 27

  19 November 2026.......................................................................................................... 27

  03 July 2026................................................................................................................. 27 15 October 2024............................................................................................................. 27

02 May 2024................................................................................................................. 27

  02 February 2024............................................................................................................ 27 14 June 2023................................................................................................................ 27
  03 March 2023............................................................................................................... 27 01 December 2022........................................................................................................... 27 30 June 2022................................................................................................................ 28 17 June 2022................................................................................................................ 28
  04 November 2021.......................................................................................................... 28

  03 November 2021.......................................................................................................... 28 30 September 2021.......................................................................................................... 28 23 June 2021................................................................................................................ 28 07 June 2021................................................................................................................ 28 13 April 2021................................................................................................................. 28 07 April 2021................................................................................................................. 29

  05 March 2021............................................................................................................... 29 23 February 2021............................................................................................................ 29 01 February 2021............................................................................................................ 29 26 January 2021............................................................................................................. 29 21 January 2021............................................................................................................. 29

Table of Contents 2

<!-- PAGE 4 -->

## 1. About Raspberry Pi Pico

Raspberry Pi Pico is a microcontroller board based on the Raspberry Pi RP2040 microcontroller chip.

Figure 1. The Raspberry Pi Pico Rev3 board.

![](imageFile1.png)

![](imageFile2.png)

Raspberry Pi Pico has been designed to be a low cost yet flexible development platform for RP2040, with the following key features:

- RP2040 microcontroller with 2 MB Flash
- Micro-USB B port for power and data (and for reprogramming the Flash)
- 40 pin 21×51 ‘DIP’ style 1 mm thick PCB with 0.1″ through-hole pins also with edge castellations
    - Exposes 26 multi-function 3.3 V General Purpose I/O (GPIO)
    - 23 GPIO are digital-only and 3 are ADC capable
    - Can be surface mounted as a module
- 3-pin ARM Serial Wire Debug (SWD) port
- Simple yet highly flexible power supply architecture
    - Various options for easily powering the unit from micro-USB, external supplies or batteries
- High quality, low cost, high availability
- Comprehensive SDK, software examples and documentation

For full details of the RP2040 microcontroller please see the **RP2040 Datasheet**, however the headline features are:

- Dual-core cortex M0+ at up to 133 MHz
    - On-chip PLL allows variable core frequency
- 264 kB multi-bank high performance SRAM
- External Quad-SPI Flash with eXecute In Place (XIP) and 16 kB on-chip cache
- High performance full-crossbar bus fabric
- On-board USB1.1 (device or host)
- 30 multi-function General Purpose IO (4 can be used for ADC)
    - 1.8-3.3 V IO Voltage (NOTE Pico IO voltage is fixed at 3.3 V)

<!-- PAGE 5 -->

- 12-bit 500 ksps Analogue to Digital Converter (ADC)
- Various digital peripherals
    - 2 × UART, 2 × I2C, 2 × SPI, 16 × PWM channels
    - 1 × Timer with 4 alarms, 1 × Real Time Counter
- 2 × Programmable IO (PIO) blocks, 8 state machines total

    - Flexible, user-programmable high-speed IO
    - Can emulate interfaces such as SD Card and VGA

Pico provides minimal (yet flexible) external circuitry to support the RP2040 chip: flash (Winbond W25Q16JV), crystal (Abracon ABM8-272-T3), power supplies and decoupling, and USB connector. The majority of the RP2040 microcontroller pins are brought to the user IO pins on the left and right edge of the board. Four RP2040 IO are used for internal functions - driving an LED, on-board Switched Mode Power Supply (SMPS) power control and sensing the system voltages.

Pico has been designed to use either soldered 0.1″ pin-headers (it is one 0.1″ pitch wider than a standard 40-pin DIP package) or can be used as a surface mountable ‘module’, as the user IO pins are also castellated. There are SMT pads underneath the USB connector and BOOTSEL button, which allow these signals to be accessed if used as a reflow-soldered SMT module.

Figure 2. The pinout of the Raspberry Pi Pico Rev3 board

Pico uses an on-board buck-boost SMPS which is able to generate the required 3.3 V (to power RP2040 and external circuitry) from a wide range of input voltages (~1.8 to 5.5 V). This allows significant flexibility in powering the unit from various sources such as a single Lithium-Ion cell, or 3 AA cells in series. Battery chargers can also be very easily integrated with the Pico powerchain.

Reprogramming the Pico Flash can be done using USB (simply drag and drop a file onto the Pico which appears as a mass storage device), or the standard Serial Wire Debug (SWD) port can reset the system and load and run code without any button presses. The SWD port can also be used to interactively debug code running on the RP2040.

## Tip

The Getting started with Raspberry Pi Pico-series book walks through loading programs onto the board, and shows how to install the C/C++ SDK and build the example C programs. See the Raspberry Pi Pico-series Python SDK book to get started with MicroPython, which is the fastest way to get code running on Pico.

![Figure page 5](input_figure_p5.png)

<!-- PAGE 6 -->

### 1.1. Raspberry Pi Pico design files

The source design files, including the schematic and PCB layout, are made available openly, with no limitations. Schematic

The full schematic is reproduced in Appendix B. Pico schematic. The schematic is also distributed alongside the layout files at Pico design files (ZIP file).

## Layout

The full CAD files, including PCB layout, can be found in the Pico design files (ZIP file). Note that Raspberry Pi Pico was designed in Cadence Allegro PCB Editor, and opening in other PCB CAD packages requires an import script or plugin.

## STEP 3D

A STEP 3D model of Raspberry Pi Pico, for 3D visualisation and fit check of designs which include Raspberry Pi Pico as a module, can be found in the Raspberry Pi Pico STEP file.

## Fritzing

A Fritzing part for use in e.g. breadboard layouts can be found in the Raspberry Pi Pico Fritzing file. Permission to use, copy, modify, and/or distribute this design for any purpose with or without fee is hereby granted.

THE DESIGN IS PROVIDED “AS IS” AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS DESIGN INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS DESIGN.

## Tip

The Hardware design with RP2040 book walks through designing a minimal RP2040-based 2-layer board ( RP2040 Minimal KiCAD designs (ZIP file) ), and another board which uses Raspberry Pi Pico as a module ( VGA KiCAD files (ZIP file) ), explaining the relevant design considerations along the way, at both the schematic and layout level.

<!-- PAGE 7 -->

## 2. Mechanical specification

The Raspberry Pi Pico is a single sided 51×21 mm 1 mm thick PCB with a micro-USB port overhanging the top edge and dual castellated/through-hole pins around the remaining edges. Pico is designed to be usable as a surface mount module as well as being in Dual Inline Package (DIP) type format, with the 40 main user pins on a 2.54 mm (0.1″) pitch grid with 1 mm holes and hence compatible with veroboard and breadboard. Pico also has 4× 2.1 mm (± 0.05 mm) drilled mounting holes to provide for mechanical fixing, see Figure 3.

Figure 3. The dimensions of the Raspberry Pi Pico Rev3 board.

### 2.1. Raspberry Pi Pico pinout

The Pico pinout has been designed to directly bring out as much of the RP2040 GPIO and internal circuitry function as possible, while also providing a suitable number of ground pins to reduce EMI (Electro Magnetic Interference) and signal crosstalk. This is important in general but especially for RP2040 which is built on a modern 40 nm silicon process and hence the digital IO edge rates are very fast.

![Figure page 7](input_figure_p7.png)

<!-- PAGE 8 -->

Figure 4. The pin numbering of the Raspberry Pi Pico Rev3 board.

## Note

The physical pin numbering is shown in Figure 4, for the pin allocation see Figure 2 or the full Raspberry Pi Pico schematics in Appendix B. Pico schematic.

A few RP2040 GPIO pins are used for internal board functions, these are: GPIO29

IP Used in ADC mode (ADC3) to measure VSYS/3 GPIO25

OP Connected to user LED GPIO24

IP VBUS sense - high if VBUS is present, else low

- GPIO23 OP Controls the on-board SMPS Power Save pin (Section 4.4. Powerchain)

Apart from GPIO and ground pins, there are 7 other pins on the main 40-pin interface: PIN40

VBUS PIN39

VSYS PIN37

3V3_EN PIN36

3V3 PIN35

ADC_VREF PIN33

AGND

![Figure page 8](input_figure_p8.png)

<!-- PAGE 9 -->

## PIN30

RUN

VBUS is the micro-USB input voltage, connected to micro-USB port pin 1. This is nominally 5 V (or 0 V if the USB is not connected or not powered).

VSYS is the main system input voltage, which can vary in the allowed range 1.8 V to 5.5 V, and is used by the on-board SMPS to generate the 3.3 V for the RP2040 and its GPIO.

3V3_EN connects to the on-board SMPS enable pin, and is pulled high (to VSYS) via a 100 kΩ resistor. To disable the 3.3 V (which also de-powers the RP2040), short this pin low.

3V3 is the main 3.3 V supply to RP2040 and its I/O, generated by the on-board SMPS. This pin can be used to power external circuitry (maximum output current will depend on RP2040 load and VSYS voltage, it is recommended to keep the load on this pin less than 300 mA).

ADC_VREF is the ADC power supply (and reference) voltage, and is generated on Pico by filtering the 3.3 V supply. This pin can be used with an external reference if better ADC performance is required.

AGND is the ground reference for GPIO26-29, there is a separate analog ground plane running under these signals and terminating at this pin. If the ADC is not used or ADC performance is not critical, this pin can be connected to digital ground.

RUN is the RP2040 enable pin, and has an internal (on-chip) pull-up resistor to 3.3 V of about ~50 kΩ. To reset RP2040, short this pin low.

Finally, there are also 6 Test Points (TP1-TP6) which can be accessed if required, for example if using as a surface mount module. These are:

- TP1 Ground (close coupled ground for differential USB signals)
- TP2 USB DM
- TP3 USB DP
- TP4 GPIO23/SMPS PS pin (do not use)
- TP5 GPIO25/LED (not recommended to be used)
- TP6 BOOTSEL

- TP1, TP2 and TP3 can be used to access the USB signals instead of using the micro-USB port. TP6 can be used to drive the system into mass-storage USB programming mode (by shorting it low at power-up). Note that TP4 is not intended to be used externally, and TP5 is not really recommended to be used as it will only swing from 0 V to the LED forward voltage (and hence can only really be used as an output with special care).

### 2.2. Surface-mount footprint

The following footprint (Figure 5) is recommended for systems which will be reflow-soldering Pico units as modules.

<!-- PAGE 10 -->

Figure 5. The SMT footprint of the Raspberry Pi Pico Rev3 board.

The footprint shows the test point locations and pad sizes as well as the 4 USB connector shell ground pads (A, B, C, D). The USB connector on Pico is a through-hole part, which provides it with mechanical strength. The USB socket pins do not protrude all the way through the board, however solder does pool at these pads during manufacture and can stop the module sitting completely flat. Hence we provide pads on the SMT module footprint to allow this solder to reflow in a controlled manner when Pico goes through reflow again.

For test points that are not used, it is acceptable to void any copper under these (with suitable clearance) on the carrier board.

Through trials with customers, we have determined that the paste stencil must be bigger than the footprint. Over-pasting the pads ensures the best possible results when soldering. The following paste stencil (Figure 6) indicates the dimensions of solder paste zones on the Pico. We recommend paste zones 163% larger than the footprint.

![Figure page 10](input_figure_p10.png)

<!-- PAGE 11 -->

## 4. Applications information

### 4.1. Programming the flash

The on-board 2 MB QSPI Flash can be (re)programmed either using the Serial Wire Debug port or by the special USB Mass Storage Device mode.

The simplest way to reprogram the Pico’s Flash is to use the USB mode. To do this, depower the board, then hold the BOOTSEL button down during board power-up (e.g. hold BOOTSEL down while connecting the USB). The Pico will then appear as a USB Mass Storage Device. Dragging a special ‘.uf2’ file onto the disk will write this file to the Flash and restart the Pico.

The USB boot code is stored in ROM on RP2040, so can not be accidentally overwritten. To get started using the SWD port see the Debugging with SWD section of Getting started with Raspberry Pi Pico-series..

### 4.2. General purpose I/O

The Raspberry Pi Pico’s GPIO is powered from the on-board 3.3 V rail and is therefore fixed at 3.3 V. The Pico exposes 26 of the 30 possible RP2040 GPIO pins by routing them straight out to Pico header pins. GPIO0 to GPIO22 are digital only and GPIO 26-28 are able to be used either as digital GPIO or as ADC inputs (software selectable).

One thing to note is that the ADC capable GPIO26-29 have an internal reverse diode to the IOVDD (3V3) rail and so the input voltage must not exceed IOVDD plus about 300 mV. Also, if the RP2040 is unpowered, applying a voltage to these GPIO pins will ‘leak’ through the diode into the IOVDD rail. Normal digital GPIO pins 0-25 (and also the debug pins) do not have this restriction and therefore voltage can safely be applied to these pins when RP2040 is unpowered.

### 4.3. Using the ADC

The RP2040 ADC does not have an on-board reference and therefore uses its own power supply as a reference. On Pico the ADC_AVDD pin (the ADC supply) is generated from the SMPS 3.3 V by using an R-C filter (201 Ω into 2.2 μF). This is a simple solution but does have the following drawbacks:

1. We are relying on the 3.3 V SMPS output accuracy which isn’t great
2. We can only do so much filtering and therefore ADC_AVDD will be somewhat noisy
3. The ADC draws current (about 150 μA if the temperature sense diode is disabled, but it varies from chip to chip) and therefore there will be an inherent offset of about 150 μA × 200 = ~30 mV. There is a small difference in current draw when the ADC is sampling (about +20 μA) so that offset will also vary with sampling as well as operating temperature.

Changing the resistance between the ADC_VREF and 3V3 pin can reduce the offset at the expense of more noise - which may be OK especially if the use case can support averaging over multiple samples.

Driving high the SMPS mode pin (GPIO23), to force the power supply into PWM mode, can greatly reduce the inherent ripple of the SMPS at light load, and therefore the ripple on the ADC supply. This does reduce the power efficiency of the board at light load, so the low-power PFM mode can be re-enabled between infrequent ADC measurements by driving GPIO23 low once more. See Section 4.4. Powerchain.

The ADC offset can be reduced by tying a second channel of the ADC to ground, and using this zero-measurement as an approximation to the offset.

For much improved ADC performance, an external 3.0 V shunt reference, such as LM4040, can be connected from the ADC_VREF pin to ground. Note that if doing this the ADC range is limited to 0-3.0 V signals (rather than 0-3.3 V), and the shunt reference will draw continuous current through the 200 Ω filter resistor (3.3 V-3.0 V)/200 = ~1.5 mA.

Note that the 1 Ω resistor on Pico (R9) is designed to (maybe) help with shunt references that would otherwise become unstable when directly connected to 2.2 μF. It also makes sure there is a little filtering even in the case that 3.3 V and ADC_VREF are shorted together (which is a valid thing to do if you don’t care about noise and want to reduce the inherent offset).

Finally, R7 is a physically large 1608 metric (0603) package resistor, so can be relatively easily removed if a user wants to isolate ADC_VREF and do their own thing with the ADC voltage, for example powering it from an entirely separate voltage (e.g. 2.5 V). Note that the ADC on RP2040 has only been qualified at 3.0/3.3 V but should work down to about 2 V.

<!-- PAGE 12 -->

### 4.4. Powerchain

Raspberry Pi Pico has been designed with a simple yet flexible power supply architecture and can easily be powered from other sources such as batteries or external supplies. Integrating the Pico with external charging circuits is also straightforward. Figure 15 shows the power supply circuitry.

Figure 15. The powerchain of the Raspberry Pi Pico Rev3 board.

![](imageFile3.png)

VBUS is the 5 V input from the micro-USB port, which is fed through a Schottky diode to generate VSYS. The VBUS to VSYS diode (D1) adds flexibility by allowing power ORing of different supplies into VSYS.

VSYS is the main system ‘input voltage’ and feeds the RT6150 buck-boost SMPS, which generates a fixed 3.3 V output for the RP2040 device and its IO (and can be used to power external circuitry). VSYS is R-C filtered and divided by 3 (by R5, R6 and C3 in the Pico schematic) and can be monitored on ADC channel 3. This can be used for example as a crude battery voltage monitor.

The buck-boost SMPS, as its name implies, can seamlessly switch from buck to boost mode, and therefore can maintain an output voltage of 3.3 V from a wide range of input voltages, ~1.8 V to 5.5 V, which allows a lot of flexibility in the choice of power source.

GPIO24 monitors the existence of VBUS, while R10 and R1 act to pull VBUS down to make sure it is 0 V if VBUS is not present.

GPIO23 controls the RT6150 PS (Power Save) pin. When PS is low (the default on Pico) the regulator is in Pulse Frequency Modulation mode, which, at light loads, saves considerable power by only turning on the switching MOSFETs occasionally to keep the output capacitor topped up. Setting PS high forces the regulator into Pulse Width Modulation (PWM) mode. PWM mode forces the SMPS to switch continuously, which reduces the output ripple considerably at light loads (which can be good for some use cases) but at the expense of much worse efficiency. Note that under heavy load the switcher will be in PWM mode irrespective of the PS pin state.

The SMPS EN pin is pulled up to VSYS by a 100 kΩ resistor and made available on Pico pin 37. Shorting this pin to ground will disable the switcher and put it into a low power state.

## Note

The RP2040 has an on-chip linear regulator (LDO) that powers the digital core at 1.1 V (nominal) from the 3.3 V supply, which is not shown in Figure 15.

### 4.5. Powering Pico

The simplest way to power Pico is to plug in the micro-USB, which will power VSYS (and therefore the system) from the 5 V USB VBUS voltage, via D1 (so VSYS becomes VBUS minus the Schottky diode drop).

If the USB port is the only power source, VSYS and VBUS can be safely shorted together to eliminate the Schottky diode drop (which improves efficiency and reduces ripple on VSYS).

If the USB port is not going to be used, it is safe to power Pico by connecting VSYS to your preferred power source (in the range ~1.8 V to 5.5 V).
